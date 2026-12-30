// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The one in the net: a hockey goalie.
//!
//! A [`Goalie`] stays between the puck and the middle of the goal, sees a shot
//! a moment after it leaves the stick, and gets something in its way: the
//! glove, the blocker, the stick, or both pads flat on the ice. What stops a
//! puck is only what it really hits ([`Gear`]); nothing decides beforehand
//! that a shot is saved.
//!
//! Measured: the hips drop 0.49 m and the pads then lie 1.40 m wide, getting
//! up goes at 0.9 m/s and slides on the knees at 1.0 m/s (a goaltender on ice,
//! Sports 2022, 10:96); knees fall at 2.8 to 3.05 m/s at most and hips are bent
//! 70 degrees in the stance (Western University theses on goalie pads); hips
//! are bent 48 degrees and turned in 23 on the ice (SportRxiv 406). Guesses:
//! how fast feet and hands go to a new place, and how much speed each piece
//! of gear leaves a puck.

use crate::ball::{Ball, GRAVITY, Goal, Touch};
use crate::duo::{Build, Fingers};
use crate::give::Give;
use crate::hockey::{Icing, Stick};
use crate::ice::{Edge, Runners};
use crate::limbs::{ANKLE, One, Shaft, Trunk};
use crate::own::{Style, Upper, smooth};
use crate::skeleton::{Globals, wrap_pi};
use crate::soccer::chance;
use crate::strides::{Carriage, Sole};
use bevy_math::{Mat3, Quat, Vec3};
use std::f32::consts::TAU;

/// What a piece of gear is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Pad,
    /// It catches.
    Glove,
    Blocker,
    /// The blade and the wide part of the shaft.
    Stick,
    /// Chest, belly, arms, thighs and mask.
    Body,
}

impl Kind {
    /// How much of its speed a puck keeps as it comes off.
    fn bounce(self) -> f32 {
        match self {
            Self::Pad => 0.30,
            Self::Blocker => 0.45,
            Self::Stick => 0.35,
            Self::Glove | Self::Body => 0.08,
        }
    }
}

/// A block that a puck can hit: X across, Y up, Z out of its face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gear {
    pub kind: Kind,
    pub at: Vec3,
    pub turn: Quat,
    pub half: Vec3,
}

/// Half a leg pad: 11 inches wide, as the rules allow.
pub const PAD: Vec3 = Vec3::new(0.140, 0.420, 0.045);
/// Half a blocker, 8 by 15 inches.
pub const BLOCKER: Vec3 = Vec3::new(0.102, 0.190, 0.025);
/// Half a catching glove.
pub const GLOVE: Vec3 = Vec3::new(0.150, 0.170, 0.050);
/// From the heel of the stick to the hand: a paddle of 26 inches.
pub const PADDLE: f32 = 0.70;
/// Seconds from the shot to the first move: what people need to see
/// something and begin.
const SEES: f32 = 0.18;
/// How far the hips come down (m), for somebody of 1.75 m.
const DROP: f32 = 0.49;
/// How fast they come up again (m/s).
const RISE: f32 = 0.9;
/// On the knees, at most: 1.0 m/s from start to stop.
const SLIDE: f32 = 1.5;
/// On the feet.
const SHUFFLE: f32 = 2.4;
const PUSH: f32 = 7.0;
/// Seconds of one step.
const STEP: f32 = 0.17;
/// Hips over the ice on the knees.
const KNEELS: f32 = 0.437;

#[derive(Clone, Copy, Debug)]
struct Foot {
    at: Vec3,
    yaw: f32,
    from: Vec3,
    /// Seconds into a step, or none.
    t: Option<f32>,
    /// 0 stands, 1 lies on the ice.
    lies: f32,
}

/// Somebody who keeps goal.
#[derive(Clone)]
pub struct Goalie {
    pub(crate) one: One,
    pub goal: Goal,
    at: Vec3,
    velocity: Vec3,
    yaw: f32,
    feet: [Foot; 2],
    /// 0 stands, 1 is on the knees, and how fast that changes.
    down: f32,
    falls: f32,
    /// Kept on the ice this long.
    stays: f32,
    /// Palms, as seen from the body, and how fast they go.
    glove: [Vec3; 2],
    block: [Vec3; 2],
    /// The blade of the stick, the same.
    blade: [Vec3; 2],
    lean: Vec3,
    roll: f32,
    /// How long a shot has been on its way, and where it comes.
    seen: f32,
    comes: Option<(f32, Vec3)>,
    off: Vec3,
    /// How long the puck is in the glove.
    held: Option<f32>,
    /// How long it has lain under them.
    over: f32,
    pub saves: u32,
    /// When they last had to do with the puck.
    last: f32,
    /// When a shot last came at them.
    shot: f32,
    skill: f32,
    seed: u32,
    n: u32,
    clock: f32,
    style: Style,
    gear: Vec<Gear>,
    /// Waist, back and neck give a little to slides, drops and stops.
    give: Option<Give>,
    give_root: Option<Vec3>,
}

impl Goalie {
    #[must_use]
    pub fn new(build: Build, goal: Goal, skill: f32, seed: u32) -> Self {
        let mut one = One::new(build);
        one.calm = true;
        let give = Give::new(&one.build.sk);
        let yaw = goal.out.x.atan2(goal.out.z);
        let at = goal.at + goal.out * 0.9;
        let feet = [1.0, -1.0].map(|s| {
            let p = at + Quat::from_rotation_y(yaw) * stance(s) * one.build.size;
            Foot { at: p, yaw, from: p, t: None, lies: 0.0 }
        });
        Self {
            one,
            goal,
            at,
            velocity: Vec3::ZERO,
            yaw,
            feet,
            down: 0.0,
            falls: 0.0,
            stays: 0.0,
            glove: [GLOVE_REST, Vec3::ZERO],
            block: [BLOCK_REST, Vec3::ZERO],
            blade: [BLADE_REST, Vec3::ZERO],
            lean: Vec3::ZERO,
            roll: 1.0,
            seen: 0.0,
            comes: None,
            off: Vec3::ZERO,
            held: None,
            over: 0.0,
            saves: 0,
            last: -9.0,
            shot: -9.0,
            skill,
            seed,
            n: 0,
            clock: 0.0,
            style: Style::relaxed(),
            gear: vec![],
            give,
            give_root: None,
        }
    }

    #[must_use]
    pub fn build(&self) -> &Build {
        &self.one.build
    }

    /// Place, heading and speed.
    #[must_use]
    pub fn place(&self) -> (Vec3, f32, Vec3) {
        (self.at, self.yaw, self.velocity)
    }

    /// How far they are down on the knees, 0 to 1.
    #[must_use]
    pub fn down(&self) -> f32 {
        self.down
    }

    /// The puck is in the glove or under it.
    #[must_use]
    pub fn has(&self) -> bool {
        self.held.is_some()
    }

    /// How long they have had it, seconds.
    #[must_use]
    pub fn held(&self) -> f32 {
        self.held.unwrap_or(0.0)
    }

    /// Pads left and right, glove, blocker, then the rest: where they are now.
    #[must_use]
    pub fn gear(&self) -> &[Gear] {
        &self.gear
    }

    /// Gives the puck away: it leaves the glove for `to`, along the ice.
    pub fn give(&mut self, puck: &mut Ball, to: Vec3) {
        if self.held.take().is_some() {
            let d = (to - puck.at).with_y(0.0);
            puck.velocity = d.normalize_or(self.goal.out) * (3.0 + d.length()).min(9.0);
        }
    }

    fn dice(&mut self) -> f32 {
        self.n += 1;
        chance(self.seed, self.n)
    }

    /// `dt` seconds later. Everybody else has moved, and the puck went from
    /// `was` to where it is now. `touch` is what it met on the way: a goal
    /// that the goalie was in time for does not count.
    pub fn step(&mut self, dt: f32, was: Vec3, puck: &mut Ball, touch: Touch, out: &mut Icing) -> Touch {
        self.clock += dt;
        (out.touched, out.sent) = (false, false);
        self.look(dt, puck);
        self.go(dt, puck);
        self.hands(dt, puck);
        self.pose(dt, puck, out);
        let mut touch = touch;
        if let Some(t) = &mut self.held {
            *t += dt;
            let g = self.gear[2];
            let to = g.at + g.turn * Vec3::Z * 0.02;
            puck.velocity = ((to - puck.at) / dt.max(1e-4)).clamp_length_max(6.0);
            puck.at += puck.velocity * dt;
        } else if self.covers(dt, puck) {
            self.held = Some(0.0);
        } else if self.meet(was, puck) {
            out.touched = true;
            if self.goal.local(puck.at).z > 0.0 {
                touch = touch.without(Touch::GOAL);
            }
        }
        touch
    }

    /// A puck that lies still under them or before their knees is theirs once
    /// they are down on it.
    fn covers(&mut self, dt: f32, puck: &Ball) -> bool {
        let near = (puck.at - self.at).with_y(0.0).length() < 0.62 * self.one.build.size;
        let lies = near && self.down > 0.9 && puck.velocity.length() < 0.6 && self.goal.local(puck.at).z > 0.03;
        self.over = if lies { self.over + dt } else { 0.0 };
        self.over > 0.30
    }

    /// Whether a shot comes, and where it will be when it is here.
    fn look(&mut self, dt: f32, puck: &Ball) {
        let g = self.goal;
        let (p, v) = (g.local(puck.at), g.local(puck.velocity + g.at));
        let plane = g.local(self.at).z.max(0.1) + 0.25;
        let shot = v.z < -6.0 && p.z > plane - 0.1 && {
            let t = (p.z + 0.0) / -v.z;
            t < 1.6 && (p.x + v.x * t).abs() < 0.5 * g.wide + 0.6
        };
        if !shot {
            (self.seen, self.comes) = (0.0, None);
            return;
        }
        if self.seen == 0.0 {
            let far = 1.0 - self.skill;
            self.off = Vec3::new(self.dice(), 0.6 * self.dice(), 0.0) * (0.35 * far);
        }
        self.seen += dt;
        self.shot = self.clock;
        if self.seen < SEES {
            return;
        }
        let t = ((p.z - plane) / -v.z).max(0.0);
        let y = p.y + v.y * t - 0.5 * GRAVITY * t * t;
        let at = g.at + Vec3::Y.cross(g.out) * (p.x + v.x * t) + g.out * plane + Vec3::Y * y.max(0.02);
        // What is far away is hard to judge.
        self.comes = Some((t, at + (Vec3::Y.cross(g.out) * self.off.x + Vec3::Y * self.off.y) * t.min(0.4) * 2.5));
    }

    /// Where to be: on the line from the puck to the middle of the net, further
    /// out the further away it is, and at the post when it is beside.
    fn spot(&self, puck: &Ball) -> Vec3 {
        let g = self.goal;
        let p = g.local(puck.at + puck.velocity.clamp_length_max(5.0) * 0.12);
        let post = 0.5 * g.wide - 0.30;
        let far = p.with_y(0.0).length();
        let out = (0.30 + 0.12 * far).clamp(0.45, 1.35);
        let z = p.z.max(0.0);
        let way = Vec3::new(p.x, 0.0, z).normalize_or(Vec3::Z);
        let q = Vec3::new((way.x * out).clamp(-post, post), 0.0, (way.z * out).max(0.32));
        g.at + Vec3::Y.cross(g.out) * q.x + g.out * q.z
    }

    /// Feet, knees and hips over the ice.
    fn go(&mut self, dt: f32, puck: &Ball) {
        let size = self.one.build.size;
        let g = self.goal;
        let away = (puck.at - self.at).with_y(0.0);
        let mut to = self.spot(puck);
        let mut drops = false;
        if let Some((_, p)) = self.comes {
            // Across, to have it before the body.
            let side = Vec3::Y.cross(g.out);
            let x = (p - self.at).dot(side);
            to = self.at + side * (x - x.clamp(-0.22, 0.22)).clamp(-0.6, 0.6);
            drops = p.y < 0.85;
        }
        let close = away.length() < 1.5 * size && puck.at.y < g.at.y + 0.3 && puck.velocity.length() < 5.0;
        drops |= close && self.held.is_none() && g.local(puck.at).z > 0.0;
        self.stays = if drops { 0.55 } else { (self.stays - dt).max(0.0) };
        // Nobody gets up with a shot on its way, or before they have it safe.
        let held = self.held.is_some_and(|t| t < 0.8);
        if drops || self.stays > 0.0 || (held && self.down > 0.5) || (self.down > 0.05 && self.falls > 0.0 && self.down < 1.0) {
            // They fall.
            self.falls = (self.falls.max(0.0) + 0.94 * GRAVITY * dt / DROP).min(3.05 / DROP);
        } else {
            let first = self.feet.iter().any(|f| f.lies < 0.15);
            let want = if self.down > 0.0 && first { -RISE / DROP } else { 0.0 };
            self.falls = if self.falls > 0.0 { 0.0 } else { self.falls + (want - self.falls).clamp(-9.0 * dt, 9.0 * dt) };
        }
        self.down += self.falls * dt;
        if self.down >= 1.0 {
            (self.down, self.falls) = (1.0, 0.0);
        } else if self.down <= 0.0 {
            (self.down, self.falls) = (0.0, 0.0);
        }
        let low = smooth(self.down);
        // Heading.
        // Who has the puck, or goes to it, does not turn after it.
        let face = if self.held.is_some() { g.out.x.atan2(g.out.z) } else if self.comes.is_some() && away.length() < 1.6 { self.yaw } else if away.length() > 0.4 { away.x.atan2(away.z) } else { self.yaw };
        let ahead = g.out.x.atan2(g.out.z);
        let face = ahead + wrap_pi(face - ahead).clamp(-1.25, 1.25);
        self.yaw = wrap_pi(self.yaw + wrap_pi(face - self.yaw).clamp(-5.0 * dt, 5.0 * dt) * (1.0 - 0.5 * low));
        // Over the ice.
        let d = (to - self.at).with_y(0.0);
        let most = SHUFFLE + (SLIDE - SHUFFLE) * low;
        // Slow enough to stop there.
        let want = d.normalize_or_zero() * (1.5 * PUSH * d.length()).sqrt().min(most) * smooth(d.length() / 0.12);
        self.velocity += (want - self.velocity).clamp_length_max(PUSH * dt);
        self.at += self.velocity * dt;
        self.at.y = g.at.y;
        self.steps(dt, to, drops);
    }

    /// What each leg does.
    fn steps(&mut self, dt: f32, to: Vec3, drops: bool) {
        let size = self.one.build.size;
        let turn = Quat::from_rotation_y(self.yaw);
        let side = turn * Vec3::X;
        // On the knees and off to one side: the other leg comes up and pushes.
        let over = (to - self.at).dot(side);
        let slides = self.down > 0.9 && over.abs() > 0.16;
        let rises = self.down > 0.0 && !drops && self.stays <= 0.0 && self.falls <= 0.0 && self.held.is_none_or(|t| t >= 0.8);
        let first = usize::from(over > 0.0);
        for k in 0..2 {
            let up = (rises && (k == first || self.feet[1 - k].lies < 0.15)) || (slides && k == first);
            let f = &mut self.feet[k];
            if self.falls > 0.0 {
                f.lies = f.lies.max(self.down);
            } else {
                f.lies = (f.lies + if up { -dt / 0.24 } else if self.down > 0.0 { dt / 0.20 } else { -dt / 0.24 }).clamp(0.0, 1.0);
            }
        }
        // Whoever stands steps to stay under the body.
        let goals = [1.0, -1.0].map(|s| self.at + self.velocity * (0.8 * STEP) + turn * stance(s) * size);
        let gaps = [0, 1].map(|k| self.feet[k].at.distance(goals[k]) + 0.25 * wrap_pi(self.yaw - self.feet[k].yaw).abs());
        for k in 0..2 {
            let other = self.feet[1 - k].t.is_some();
            let next = !other && gaps[k] >= gaps[1 - k];
            let f = &mut self.feet[k];
            if f.lies > 0.5 {
                // It goes along with the body.
                (f.at, f.yaw, f.t) = (self.at + turn * stance([1.0, -1.0][k]) * size, self.yaw, None);
                f.from = f.at;
                continue;
            }
            match &mut f.t {
                None if next && gaps[k] > 0.09 => (f.t, f.from) = (Some(0.0), f.at),
                None => {}
                Some(t) => {
                    *t += dt;
                    let u = smooth((*t / STEP).min(1.0));
                    let left = STEP - *t;
                    f.at = f.from.lerp(goals[k], u);
                    f.yaw += wrap_pi(self.yaw - f.yaw) * (dt / (left.max(0.0) + dt)).min(1.0);
                    if left <= 0.0 {
                        f.t = None;
                    }
                }
            }
        }
    }

    /// Where glove, blocker and blade go.
    fn hands(&mut self, dt: f32, puck: &Ball) {
        let size = self.one.build.size;
        let (yaw, floor) = (Quat::from_rotation_y(self.yaw), self.at.y);
        let see = |p: Vec3| yaw.inverse() * (p - self.at) / size;
        let low = smooth(self.down);
        let sink = Vec3::Y * (-0.30 * low);
        let mut glove = GLOVE_REST + sink * 0.9;
        let mut block = BLOCK_REST;
        let mut blade = BLADE_REST + Vec3::Z * (0.05 * low);
        let mut quick = [14.0, 14.0];
        if let Some((_, p)) = self.comes {
            let q = see(p);
            quick = [26.0, 24.0];
            if p.y - floor > 0.30 || q.x.abs() > 0.62 {
                if q.x > -0.12 {
                    glove = Vec3::new(q.x, q.y, 0.42);
                } else {
                    block = Vec3::new(q.x + 0.02, q.y - 0.05, 0.42);
                }
            } else {
                // Low: the blade to it, and a hand over each pad.
                blade.x = q.x.clamp(-0.10, 0.22);
                glove = glove.lerp(Vec3::new(q.x.max(0.22), 0.30, 0.42), 0.5);
            }
        } else if self.held.is_some_and(|t| t < 0.9) {
            // Drawn in to the chest.
            glove = Vec3::new(0.10, 0.72 - 0.26 * low, 0.40);
        } else if self.held.is_some() {
            glove = Vec3::new(0.34, 0.34, 0.46);
        } else {
            let q = see(puck.at);
            let slow = puck.velocity.length() < 2.5;
            if slow && q.with_y(0.0).length() < 1.0 && q.z > 0.15 && self.down > 0.6 && self.goal.local(puck.at).z > 0.02 {
                // It lies there: a hand on it.
                glove = Vec3::new(q.x.clamp(-0.25, 0.60), 0.07, q.z.clamp(0.30, 0.72));
                quick[0] = 18.0;
            }
        }
        // Critically damped, and not faster than hands are.
        let go = |[p, v]: &mut [Vec3; 2], to: Vec3, quick: f32| {
            *v = (*v + (to - *p) * (quick * quick * dt)) / (1.0 + quick * dt).powi(2);
            *v = v.clamp_length_max(7.0);
            *p += *v * dt;
        };
        go(&mut self.glove, glove, quick[0]);
        go(&mut self.block, block, quick[1]);
        go(&mut self.blade, blade, 20.0);
        // The trunk goes along with what the hands do.
        let lean = Vec3::new(0.0, 0.30 * ((self.glove[0].x - GLOVE_REST.x).max(0.0) + (self.block[0].x - BLOCK_REST.x).min(0.0)), 0.0);
        self.lean += (lean - self.lean) * (1.0 - (-10.0 * dt).exp());
    }

    fn pose(&mut self, dt: f32, puck: &Ball, out: &mut Icing) {
        let size = self.one.build.size;
        let yaw = Quat::from_rotation_y(self.yaw);
        let g = &mut out.body;
        let floor = self.at.y;
        let low = self.down;
        let stand = Runners::Blades.stand();
        let tilt = yaw.inverse() * self.velocity;
        let turn = yaw * Quat::from_rotation_z(-0.03 * tilt.x) * Quat::from_rotation_x(0.42 - 0.27 * smooth(low));
        let mut hips = self.at + yaw * Vec3::new(0.02 * tilt.x, 0.0, -0.17 + 0.15 * low) * size;
        hips.y = floor + (KNEELS + DROP * (1.0 - low)) * size;
        let stood = [0, 1].map(|k| {
            let f = &self.feet[k];
            let up = f.t.map_or(0.0, |t| (std::f32::consts::PI * (t / STEP).min(1.0)).sin()) * 0.018;
            Sole { ankle: f.at + Vec3::Y * (ANKLE * size + stand + up), turn: Quat::from_rotation_y(f.yaw + [0.16, -0.16][k]), toe: 0.0 }
        });
        // Never higher than the legs are long.
        for (k, s) in stood.iter().enumerate() {
            hips.y = hips.y.min(self.one.hips_over(k, hips, turn, s.ankle) + 0.6 * self.feet[k].lies * size);
        }
        let breath = (self.clock * TAU / 2.6).sin();
        let bend = Vec3::new(0.42 - 0.18 * smooth(low), 0.0, 0.0) + self.lean;
        let c = Carriage { hips, turn, upper: Upper::standing(&self.style, breath), w: 0.0, bend, soles: stood, knees: [0.18; 2], arms: [[0.3, 0.7, 0.8]; 2] };
        self.one.carry(&c, g);
        self.legs(yaw, floor, &stood, g);
        self.one.look(yaw, &Trunk { look: Vec3::ONE, ..Trunk::default() }, puck.at, g);
        if let Some(give) = &mut self.give {
            let root = g.pos[self.one.joints.trunk[0]];
            if !root.is_finite() || !dt.is_finite() {
                give.reset();
                self.give_root = None;
            } else if dt > 0.0 {
                let max_step = (12.0 * dt).max(1.0);
                let jumped = self
                    .give_root
                    .is_some_and(|was| was.distance_squared(root) > max_step * max_step);
                if dt > 0.25 || jumped {
                    give.reset();
                    self.give_root = Some(root);
                } else {
                    self.give_root = Some(root);
                    give.rides(dt, &self.one, g);
                }
            }
        }
        let arm_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        self.arms(arm_dt, yaw, out);
        self.wear(yaw, out);
        let closed = Fingers { curl: 0.85, ..Fingers::default() };
        out.fingers = [Fingers { curl: if self.held.is_some() { 0.75 } else { 0.35 }, ..Fingers::default() }, closed];
        out.free = [1.0, 0.0];
        let feet = self.one.joints.legs.map(|l| l[2]);
        out.edges = Some(feet.map(|j| Edge::under(out.body.pos[j], out.body.rot[j], size, Runners::Blades)));
    }

    /// Legs that lie on the ice: the knee on it before the hip, the shin out
    /// to the side.
    fn legs(&self, yaw: Quat, floor: f32, stood: &[Sole; 2], g: &mut Globals) {
        let size = self.one.build.size;
        for k in 0..2 {
            let lies = self.feet[k].lies;
            if lies <= 0.0 {
                continue;
            }
            let s = [1.0, -1.0][k];
            let leg = self.one.joints.legs[k];
            let sk = &self.one.build.sk;
            let shin = sk.offsets[leg[2]].length();
            let hip = g.pos[leg[0]];
            let base = self.at.with_y(floor);
            let knee = base + yaw * Vec3::new(0.24 * s, 0.10, 0.235) * size;
            let way = (yaw * Vec3::new(0.80 * s, 0.09, -0.60)).normalize();
            let ankle = knee + way * shin;
            let to = stood[k].ankle.lerp(ankle, lies);
            let mid = hip.lerp(to, 0.5);
            // The knee in the stance is where it was; it goes down and in.
            let was = g.pos[leg[1]] - mid;
            let pole = was.normalize_or(Vec3::Z).lerp((knee - hip.lerp(ankle, 0.5)).normalize_or(Vec3::Z), lies);
            // In the boot the toes point some way along the shin. The steel
            // rolls over the ice, not into it.
            let mut to = to;
            for _ in 0..3 {
                self.one.limb(leg, to, pole, Vec3::NEG_Y, Vec3::Z, g);
                let boot = stood[k].turn.slerp(g.rot[leg[1]] * Quat::from_rotation_x(0.75), lies);
                self.one.set(leg[2], boot, g);
                let (at, turn) = Edge::under(g.pos[leg[2]], boot, size, Runners::Blades).frame(size);
                let deep = floor - at.y + (turn * Vec3::Z).y.abs() * 0.16 * size;
                to.y += deep.max(0.0);
            }
            if let Some(toe) = sk.parents.iter().position(|p| *p == Some(leg[2])) {
                self.one.set(toe, g.rot[leg[2]], g);
            }
        }
    }

    fn arms(&mut self, dt: f32, yaw: Quat, out: &mut Icing) {
        let size = self.one.build.size;
        let g = &mut out.body;
        let world = |p: Vec3| self.at + yaw * (p * size);
        // The glove: open towards the puck, fingers up and out.
        let reach = |k: usize, p: Vec3, g: &Globals| {
            let shoulder = g.pos[self.one.joints.arms[k][1]];
            shoulder + (p - shoulder).clamp_length_max(0.60 * size)
        };
        let at = reach(0, world(self.glove[0]), g);
        let high = smooth((at.y - self.at.y) / size / 0.45);
        let faces = yaw * Vec3::new(-0.15, -0.9 * (1.0 - high) + 0.05, 1.0 - 0.6 * (1.0 - high));
        let fingers = yaw * Vec3::new(0.62, 0.65 * high, 0.9 * (1.0 - high));
        let pole = yaw * Vec3::new(0.55, -0.8, -0.35);
        let aim = self.one.palm_on(0, at, faces, fingers, pole);
        self.one.arm_along(0, &[(aim, 1.0)], g);
        // The stick: its blade flat on the ice before the feet, the hand where
        // the paddle ends.
        let hand = world(self.block[0]);
        let lifts = smooth((self.block[0].y - BLOCK_REST.y).abs() / 0.25);
        let tip = world(self.blade[0]);
        let toe = yaw * Vec3::new(0.97, 0.0, 0.24);
        let heel = tip - toe * Stick::HALF;
        let up = (hand - heel).normalize_or(Vec3::Y);
        // On the ice the hand goes to the shaft, up in the air the stick comes
        // along with the hand.
        let hand = (heel + up * (PADDLE * size)).lerp(hand, lifts);
        let hand = reach(1, hand, g);
        let mut heel = hand - up * (PADDLE * size);
        heel.y = heel.y.max(self.at.y + 0.004);
        let up = (hand - heel).normalize_or(Vec3::Y);
        let shoulder = g.pos[self.one.joints.arms[1][1]];
        let elbow = shoulder.lerp(hand, 0.45) + yaw * Vec3::new(-0.17, -0.16, -0.12) * size;
        let pole = (elbow - shoulder.lerp(hand, 0.5)).normalize_or(Vec3::NEG_Y);
        let mut room = Globals::default();
        let aim = self.one.grasp(dt, 1, Shaft { at: hand, thumb: -up, radius: 0.016 }, (elbow, pole), (&mut self.roll, (-0.6, 2.2)), g, &mut room);
        self.one.arm_along(1, &[(aim, 1.0)], g);
        let toe = toe.lerp((toe - up * toe.dot(up)).normalize_or(toe), lifts).normalize_or(toe);
        out.stick = Stick { blade: heel + toe * Stick::HALF, toe, up, shots: 0 };
    }

    /// The gear goes where the body is.
    fn wear(&mut self, yaw: Quat, out: &Icing) {
        let size = self.one.build.size;
        let g = &out.body;
        let j = &self.one.joints;
        let floor = self.at.y;
        let frame = |up: Vec3, face: Vec3| {
            let up = up.normalize_or(Vec3::Y);
            let z = face.reject_from_normalized(up).normalize_or(up.any_orthonormal_vector());
            Quat::from_mat3(&Mat3::from_cols(up.cross(z), up, z))
        };
        let mut gear = Vec::with_capacity(16);
        let ahead = yaw * Vec3::Z;
        for k in 0..2 {
            let [_, knee, ankle] = j.legs[k];
            let lies = smooth(self.feet[k].lies);
            let up = g.pos[knee] - g.pos[ankle];
            // It turns round the leg until it faces the puck.
            let own = g.rot[knee] * Vec3::Z;
            let turn = frame(up, own.lerp(ahead + Vec3::Y * 0.10, lies));
            let mut at = g.pos[ankle].lerp(g.pos[knee], 0.62) + turn * Vec3::Z * (0.095 * size);
            // Its edge lies on the ice.
            at.y = at.y + (floor + PAD.x * size - at.y) * lies;
            gear.push(Gear { kind: Kind::Pad, at, turn, half: PAD * size });
        }
        for (k, kind, half) in [(0, Kind::Glove, GLOVE), (1, Kind::Blocker, BLOCKER)] {
            let [_, _, fore, hand] = j.arms[k];
            let p = self.one.build.palms[k];
            let (rot, wrist) = (g.rot[hand], g.pos[hand]);
            let palm = wrist + rot * p.at;
            let (turn, at) = if k == 0 {
                let turn = frame(rot * p.fingers, rot * p.faces);
                (turn, palm + turn * Vec3::new(0.0, 0.03, 0.03) * size)
            } else {
                // On the back of the hand and along the forearm.
                let turn = frame(g.pos[fore] - wrist, -(rot * p.faces));
                (turn, palm + turn * Vec3::new(0.0, 0.05, 0.065) * size)
            };
            gear.push(Gear { kind, at, turn, half: half * size });
        }
        let bone = |a: Vec3, b: Vec3, half: Vec3, face: Vec3| Gear { kind: Kind::Body, at: 0.5 * (a + b), turn: frame(b - a, face), half: Vec3::new(half.x, 0.5 * a.distance(b) + half.y, half.z) * Vec3::new(size, 1.0, size) };
        let chest = g.rot[j.trunk[3]] * Vec3::Z;
        gear.push(bone(g.pos[j.trunk[0]], g.pos[j.neck[0]], Vec3::new(0.23, 0.0, 0.15), chest));
        for k in 0..2 {
            gear.push(bone(g.pos[j.legs[k][0]], g.pos[j.legs[k][1]], Vec3::new(0.11, 0.0, 0.11), ahead));
            gear.push(bone(g.pos[j.arms[k][1]], g.pos[j.arms[k][2]], Vec3::new(0.08, 0.02, 0.08), chest));
            gear.push(bone(g.pos[j.arms[k][2]], g.pos[j.arms[k][3]], Vec3::new(0.065, 0.0, 0.065), chest));
        }
        let head = j.neck[2];
        gear.push(Gear { kind: Kind::Body, at: g.pos[head] + g.rot[head] * Vec3::new(0.0, 0.10, 0.03) * size, turn: g.rot[head], half: Vec3::new(0.12, 0.14, 0.14) * size });
        let s = out.stick;
        let face = s.toe.cross(s.up).normalize_or(ahead);
        let face = if face.dot(ahead) < 0.0 { -face } else { face };
        gear.push(Gear { kind: Kind::Stick, at: s.blade + Vec3::Y * 0.045, turn: frame(face.cross(s.toe), face), half: Vec3::new(0.19, 0.045, 0.013) });
        gear.push(Gear { kind: Kind::Stick, at: s.heel() + s.up * (0.5 * PADDLE * size), turn: frame(s.up, face), half: Vec3::new(0.045, 0.5 * PADDLE * size, 0.013) });
        self.gear = gear;
    }

    /// One more shot stopped; what comes off them and back is the same one.
    fn count(&mut self) {
        if self.clock - self.shot < 0.5 && self.clock - self.last > 1.0 {
            self.saves += 1;
        }
        self.last = self.clock;
    }

    /// What the puck runs into on its way from `was`.
    fn meet(&mut self, was: Vec3, puck: &mut Ball) -> bool {
        let way = puck.at - was;
        if puck.at.distance(self.at) > 3.0 + way.length() {
            return false;
        }
        let n = (way.length() / 0.015).ceil().max(1.0) as usize;
        let r = 0.026;
        for i in 1..=n {
            let p = was + way * (i as f32 / n as f32);
            for g in &self.gear {
                let q = g.turn.inverse() * (p - g.at);
                let (n, deep) = if g.kind == Kind::Body {
                    // Chest, belly, legs, arms and mask are rounded anatomy, so a
                    // puck rolls off instead of sitting flat on top of a box face.
                    let inv = Vec3::ONE / g.half;
                    let u = q * inv;
                    let ul = u.length();
                    if ul > 1e-6 {
                        let n_loc = (u * inv).normalize_or(Vec3::Z);
                        let surf = q / ul;
                        let signed = (q - surf).dot(n_loc);
                        if signed >= r {
                            continue;
                        }
                        (n_loc, r - signed)
                    } else {
                        (Vec3::Z, r + g.half.z)
                    }
                } else {
                    let near = q.clamp(-g.half, g.half);
                    let gap = q.distance(near);
                    if gap >= r {
                        continue;
                    }
                    // Out by the side it is nearest to, or came in by.
                    if gap > 1e-4 {
                        ((q - near) / gap, r - gap)
                    } else {
                        let left = g.half - q.abs();
                        let a = if left.z <= left.x.min(left.y) || q.z > 0.0 { Vec3::Z * q.z.signum() } else if left.x < left.y { Vec3::X * q.x.signum() } else { Vec3::Y * q.y.signum() };
                        (a, r + (g.half - q.abs()).dot(a.abs()))
                    }
                };
                let n = g.turn * n;
                let v = puck.velocity - self.velocity;
                let into = v.dot(n);
                if g.kind == Kind::Glove && (v.length() > 1.0 && into < 0.0 || v.length() < 2.5 && self.down > 0.6) {
                    self.held = Some(0.0);
                    self.count();
                    puck.at = p;
                    return true;
                }
                if into >= 0.0 {
                    continue;
                }
                puck.at = p + n * deep;
                puck.at.y = puck.at.y.max(self.at.y + crate::ball::Make::PUCK_HIGH);
                let bounce = g.kind.bounce();
                let push = -(1.0 + bounce) * into;
                // Coulomb friction (matching ball.rs): hard shots still deaden,
                // while a gentle resting contact slides off instead of sticking per frame.
                let mu = if g.kind == Kind::Body { 0.30 } else { 0.20 };
                let along = v - n * into;
                let drop = (mu * push).min(along.length());
                puck.velocity = self.velocity + along - along.normalize_or_zero() * drop - n * (into * bounce);
                self.count();
                (self.seen, self.comes) = (0.0, None);
                return true;
            }
        }
        false
    }
}

/// The feet in the stance: wider than the shoulders.
fn stance(s: f32) -> Vec3 {
    Vec3::new(0.33 * s, 0.0, 0.0)
}

/// Hands and blade in the stance, for somebody of 1.75 m.
const GLOVE_REST: Vec3 = Vec3::new(0.42, 0.72, 0.40);
const BLOCK_REST: Vec3 = Vec3::new(-0.40, 0.58, 0.36);
const BLADE_REST: Vec3 = Vec3::new(0.02, 0.004, 0.56);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ball::Make;

    const DT: f32 = 1.0 / 60.0;

    fn keeper(seed: u32) -> Goalie {
        Goalie::new(Build::plain(1.82), Goal::hockey(Vec3::ZERO, 0.0), 0.9, seed)
    }

    /// A shot from `from`, and what became of it: the goalie, what the puck
    /// met, and all that was seen on the way.
    fn shoot(me: &mut Goalie, from: Vec3, to: Vec3, fast: f32, mut see: impl FnMut(&Goalie, &Icing, &Ball)) -> Touch {
        let mut now = Icing::default();
        let mut puck = Ball::of(Make::PUCK, from);
        let mut step = |me: &mut Goalie, puck: &mut Ball| {
            let was = puck.at;
            let touch = if me.has() { Touch::default() } else { puck.step_among(DT, 0.0, &[me.goal]) };
            let touch = me.step(DT, was, puck, touch, &mut now);
            see(me, &now, puck);
            touch
        };
        for _ in 0..60 {
            step(me, &mut puck);
        }
        let d = to - from;
        let t = d.with_y(0.0).length() / fast;
        puck.velocity = (d / t).with_y(d.y / t + 0.5 * GRAVITY * t);
        let mut all = Touch::default();
        for _ in 0..75 {
            all |= step(me, &mut puck);
        }
        all
    }

    /// Shots from 10 m, all over the mouth: real goalies had 119 of 172 when
    /// good shooters aimed, and have 90 of 100 over a season.
    #[test]
    fn stops_as_many_as_a_real_one() {
        let (mut all, mut stopped, mut by) = (0, 0, [0; 3]);
        for n in 0..240u32 {
            let mut me = keeper(n);
            let r = |k: u32| chance(77, n * 4 + k) * 0.5 / 0.5;
            let side = r(0).clamp(-1.0, 1.0);
            let (x, y) = (0.94 * (r(1) * 1.4).clamp(-1.0, 1.0), (0.5 + 0.7 * r(2)).clamp(0.02, 0.96));
            let from = Quat::from_rotation_y(side * 0.9) * Vec3::new(0.0, 0.013, 10.0);
            let to = me.goal.mouth(x, y);
            let goal = shoot(&mut me, from, to, 26.0, |_, _, _| {}).contains(Touch::GOAL);
            all += 1;
            stopped += usize::from(!goal);
            by[(y * 2.99) as usize] += usize::from(goal);
        }
        println!("stopped {stopped} of {all}; past low, middle, high: {by:?}");
        let share = stopped as f32 / all as f32;
        assert!((0.65..0.93).contains(&share), "{share}");
    }

    /// Down as measured: knees at 3.05 m/s give or take 0.64.
    #[test]
    fn drops_like_a_real_one() {
        let mut me = keeper(3);
        let size = me.one.build.size;
        let (hips, knee) = (me.one.joints.trunk[0], me.one.joints.legs[0][1]);
        let (mut was, mut fast, mut high, mut deep, mut wide, mut joints) = (None::<(Vec3, Vec3)>, 0.0f32, 0.0f32, 9.0f32, 0.0f32, [0.0; 3]);
        let (mut under, mut pain, mut jump) = (9.0f32, 0.0f32, 0.0f32);
        let (mut falls, mut lands) = (None, None);
        let mut frame = 0;
        let mut bones = None::<Globals>;
        shoot(&mut me, Vec3::new(1.0, 0.013, 10.0), Vec3::new(0.35, 0.05, 0.0), 26.0, |me, now, _| {
            let g = &now.body;
            frame += 1;
            let p = (g.pos[hips], g.pos[knee]);
            if let Some(w) = was {
                fast = fast.max((w.1.y - p.1.y) / DT);
            }
            was = Some(p);
            high = high.max(p.0.y);
            deep = deep.min(p.0.y);
            if me.down > 0.0 && falls.is_none() { falls = Some(frame) }
            if me.down >= 1.0 && lands.is_none() {
                lands = Some(frame);
                let toes = [0, 1].map(|k| {
                    let l = me.one.joints.legs[k][2];
                    g.pos[l] + g.rot[l] * Vec3::Z * 0.20 * size
                });
                wide = toes[0].distance(toes[1]);
                let l = me.one.joints.legs[0][0];
                let rule = me.one.rules.rules[l].unwrap();
                joints = rule.read(me.one.rules.turn(g, l)).map(f32::to_degrees);
            }
            for e in now.edges.unwrap() {
                let (at, turn) = e.frame(size);
                for z in [-0.14, 0.14] {
                    let y = (at + turn * Vec3::Z * z * size).y;
                    if y < under { under = y; println!("{frame}: blade {z} at {y:.3}, down {:.2} lies {:.2} ankle {:.2}", me.down, me.feet[0].lies, g.pos[me.one.joints.legs[0][2]].y); }
                }
            }
            for j in 0..g.pos.len() {
                let q = me.one.rules.pain(g, j);
                if q > pain { pain = q; println!("{frame}: {} hurts {q:.2}, down {:.2}", me.one.build.sk.names[j], me.down); }
                if let Some(b) = &bones {
                    let v = b.pos[j].distance(g.pos[j]) / DT;
                    if v > jump { jump = v; if v > 5.0 { println!("{frame}: {} at {v:.1} m/s", me.one.build.sk.names[j]); } }
                }
            }
            bones = Some(g.clone());
        });
        let takes = (lands.unwrap() - falls.unwrap()) as f32 * DT;
        println!("drop {:.2} m in {takes:.2} s, knee {fast:.2} m/s, {wide:.2} m wide, hip bend, open, turn {joints:.0?}, lowest blade {under:.3}, pain {pain:.2}", high - deep);
        assert!((0.44..0.56).contains(&((high - deep) / size)), "{}", high - deep);
        assert!((1.2..1.5).contains(&(wide / size)), "{wide}");
        assert!((0.22..0.36).contains(&takes) && fast < 3.69, "{takes} {fast}");
        assert!(under > -0.03 && pain < 2.5 && jump < 12.0, "{under} {pain} {jump}");
    }

    /// Follows a puck that goes from side to side, on its feet, which do not
    /// slip.
    #[test]
    fn stays_between_puck_and_net() {
        let mut me = keeper(5);
        let mut now = Icing::default();
        let (mut worst, mut slip, mut pain) = (0.0f32, 0.0f32, 0.0f32);
        let mut was = None::<[Vec3; 2]>;
        for i in 0..60 * 12 {
            let a = 0.9 * (i as f32 * DT * 0.9).sin();
            let mut puck = Ball::of(Make::PUCK, Vec3::new(a.sin(), 0.0, a.cos()) * 7.0 + Vec3::Y * 0.013);
            let p = puck.at;
            me.step(DT, p, &mut puck, Touch::default(), &mut now);
            if i > 60 {
                let to = p.with_y(0.0).normalize();
                worst = worst.max(me.at.reject_from_normalized(to).length());
                for j in 0..now.body.pos.len() { pain = pain.max(me.one.rules.pain(&now.body, j)); }
                let feet = me.one.joints.legs.map(|l| now.body.pos[l[2]]);
                if let Some(w) = was {
                    for k in 0..2 {
                        if me.feet[k].t.is_none() { slip = slip.max(w[k].distance(feet[k]) / DT); }
                    }
                }
                was = Some(feet);
            }
        }
        println!("off the line {worst:.2} m, standing foot {slip:.2} m/s, pain {pain:.2}");
        assert!(worst < 0.30 && slip < 1.2 && pain < 2.5 && me.down == 0.0);
    }

    /// A puck dropped onto the goalie's mask rolls off to the ice instead of
    /// sticking on top of a flat box collider.
    #[test]
    fn puck_slides_off_goalie_mask() {
        let mut me = keeper(11);
        let mut now = Icing::default();
        let mut puck = Ball::of(Make::PUCK, Vec3::new(0.0, 2.0, 5.0));
        me.step(DT, puck.at, &mut puck, Touch::default(), &mut now);
        let head = me.gear.iter().rev().nth(2).expect("head gear");
        assert_eq!(head.kind, Kind::Body);
        puck.at = head.at + head.turn * Vec3::new(0.015, head.half.y + 0.025, 0.0);
        puck.velocity = Vec3::ZERO;
        for _ in 0..90 {
            let was = puck.at;
            let touch = puck.step_among(DT, 0.0, &[me.goal]);
            me.step(DT, was, &mut puck, touch, &mut now);
        }
        assert!(puck.at.y < 0.1, "puck stayed up on goalie at {:?}", puck.at);
    }

    fn angle_deg(a: Quat, b: Quat) -> f32 {
        let q = (a.conjugate() * b).normalize();
        (2.0 * Vec3::new(q.x, q.y, q.z).length().atan2(q.w.abs())).to_degrees()
    }

    fn run_goalie_pair(
        rate: f32,
        seconds: f32,
        puck_at: impl Fn(f32) -> Vec3,
    ) -> ([f32; 2], [f32; 2], f32) {
        let dt = 1.0 / rate;
        let mut live = keeper(17);
        let mut stiff = live.clone();
        assert!(live.give.is_some());
        stiff.give.as_mut().unwrap().much = 0.0;
        let chest = live.one.joints.trunk[3];
        let head = live.one.joints.neck[2];
        let mut out_l = Icing::default();
        let mut out_s = Icing::default();
        let mut peak = [0.0f32; 2];
        let mut end = [0.0f32; 2];
        let mut head_gear_shift = 0.0f32;
        let steps = (seconds * rate) as usize;
        for i in 0..steps {
            let t = i as f32 * dt;
            let p = puck_at(t);
            let mut pl = Ball::of(Make::PUCK, p);
            let mut ps = Ball::of(Make::PUCK, p);
            live.step(dt, p, &mut pl, Touch::default(), &mut out_l);
            stiff.step(dt, p, &mut ps, Touch::default(), &mut out_s);
            let d_chest = angle_deg(out_l.body.rot[chest], out_s.body.rot[chest]);
            let d_head = angle_deg(out_l.body.rot[head], out_s.body.rot[head]);
            peak = [peak[0].max(d_chest), peak[1].max(d_head)];
            end = [d_chest, d_head];
            let gl = live.gear().iter().rev().nth(2).unwrap();
            let gs = stiff.gear().iter().rev().nth(2).unwrap();
            let expected_head = out_l.body.pos[head]
                + out_l.body.rot[head] * Vec3::new(0.0, 0.10, 0.03) * live.one.build.size;
            assert!(gl.at.distance(expected_head) < 1e-4, "head gear missed post-Give head");
            head_gear_shift = head_gear_shift.max(gl.at.distance(gs.at));
        }
        (peak, end, head_gear_shift)
    }

    #[test]
    fn standing_still() {
        // At z = 5.0, spot() places the goalie right at spawn z = 0.90 (no shuffle).
        let (peak, end, _) = run_goalie_pair(60.0, 2.0, |_| Vec3::new(0.0, 0.013, 5.0));
        assert!(peak[0] < 0.05 && peak[1] < 0.05, "peak {peak:?}");
        assert!(end[0] < 0.05 && end[1] < 0.05, "end {end:?}");
    }

    #[test]
    fn lunge_stop_gives_and_settles() {
        let (peak, end, gear_shift) = run_goalie_pair(60.0, 3.5, |t| {
            if t < 0.6 {
                Vec3::new(0.0, 0.013, 7.0)
            } else if t < 1.2 {
                Vec3::new(4.5, 0.013, 4.0)
            } else if t < 1.5 {
                Vec3::new(-3.5, 0.013, 5.0)
            } else {
                Vec3::new(-3.5, 0.013, 5.0)
            }
        });
        assert!(peak[0] > 0.25 && peak[1] > 0.25, "peak {peak:?}");
        assert!(gear_shift > 0.002, "gear_shift {gear_shift}");
        assert!(end[0] < peak[0] * 0.35 && end[1] < peak[1] * 0.35, "peak {peak:?} end {end:?}");
    }

    #[test]
    fn rate_consistent_and_teleport_safe() {
        let path = |t: f32| {
            if t < 0.5 {
                Vec3::new(0.0, 0.013, 7.0)
            } else if t < 1.1 {
                Vec3::new(4.5, 0.013, 4.0)
            } else {
                Vec3::new(0.0, 0.013, 7.0)
            }
        };
        let (p60, _, _) = run_goalie_pair(60.0, 2.0, path);
        let (p120, _, _) = run_goalie_pair(120.0, 2.0, path);
        for k in 0..2 {
            let ratio = p120[k] / p60[k].max(1e-4);
            assert!((0.65..1.55).contains(&ratio), "p60 {p60:?} p120 {p120:?}");
        }

        // Teleport resets Give cleanly and gear stays locked to post-Give body.
        let mut live = keeper(23);
        let mut stiff = live.clone();
        stiff.give.as_mut().unwrap().much = 0.0;
        let chest = live.one.joints.trunk[3];
        let head = live.one.joints.neck[2];
        let mut out_l = Icing::default();
        let mut out_s = Icing::default();
        for _ in 0..30 {
            let p = Vec3::new(3.5, 0.013, 5.0);
            let mut pl = Ball::of(Make::PUCK, p);
            let mut ps = Ball::of(Make::PUCK, p);
            live.step(DT, p, &mut pl, Touch::default(), &mut out_l);
            stiff.step(DT, p, &mut ps, Touch::default(), &mut out_s);
        }
        let jump = Vec3::new(10.0, 0.0, 0.0);
        live.at += jump;
        stiff.at += jump;
        for f in &mut live.feet { f.at += jump; f.from += jump; }
        for f in &mut stiff.feet { f.at += jump; f.from += jump; }
        let p = jump + Vec3::new(0.0, 0.013, 5.0);
        let mut pl = Ball::of(Make::PUCK, p);
        let mut ps = Ball::of(Make::PUCK, p);
        live.step(DT, p, &mut pl, Touch::default(), &mut out_l);
        stiff.step(DT, p, &mut ps, Touch::default(), &mut out_s);
        let d_chest = angle_deg(out_l.body.rot[chest], out_s.body.rot[chest]);
        let d_head = angle_deg(out_l.body.rot[head], out_s.body.rot[head]);
        assert!(d_chest < 1e-3 && d_head < 1e-3, "teleport spike {d_chest} {d_head}");

        // Gear chest hitbox matches post-Give body joints.
        let torso_mid = 0.5 * (out_l.body.pos[live.one.joints.trunk[0]] + out_l.body.pos[live.one.joints.neck[0]]);
        assert!(live.gear()[4].at.distance(torso_mid) < 1e-4);

        // dt > 0.25 resets safely without huge loop or NaN.
        let mut pl = Ball::of(Make::PUCK, p);
        live.step(0.5, p, &mut pl, Touch::default(), &mut out_l);
        assert!(out_l.body.pos.iter().all(|v| v.is_finite()));
        assert!(out_l.body.rot.iter().all(|q| q.is_finite()));

        // NaN dt in pose resets Give and clears give_root safely.
        let mut nan_case = keeper(29);
        let mut out_n = Icing::default();
        let pn = Ball::of(Make::PUCK, Vec3::new(0.0, 0.013, 7.0));
        nan_case.pose(DT, &pn, &mut out_n);
        assert!(nan_case.give_root.is_some());
        nan_case.pose(f32::NAN, &pn, &mut out_n);
        assert!(nan_case.give_root.is_none());
        let mut resume = Icing::default();
        nan_case.at = Vec3::new(0.0, 0.0, 0.9);
        nan_case.pose(DT, &pn, &mut resume);
        assert!(resume.body.pos.iter().all(|v| v.is_finite()));
        assert!(resume.body.rot.iter().all(|q| q.is_finite()));
    }
}
