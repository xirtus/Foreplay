// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Running it out: what a body does when whatever carried it stops.
//!
//! A board hits a curb, somebody jumps off a cart or gets shoved: the body
//! keeps its speed, turns to face where it is going, and puts one foot after
//! the other under itself until it stands. No clips. Hips are a weight on a
//! spring over the ground; each foot swings to where the hips will be, then
//! stays on its print until the leg can no longer reach it.
//!
//! [`Runout::trip`] is the same for somebody who means to go on: a foot got
//! caught, the body tips over it, and quick steps get the feet back under.
//! People do that in one of two ways (Eng, Winter and Patla 1994, "Strategies
//! for recovery from a trip in early and late swing during human walking"):
//! caught early in the step the same foot is lifted over, caught late it goes
//! down where it is and the other one makes the saving step.

use crate::body::{heel_turn, heel_up};
use crate::ik::two_bone;
use crate::joints::soft_limit;
use crate::skeleton::{Globals, Leg, Rig, Skeleton, wrap_pi, yaw_of};
use bevy_math::{Quat, Vec3};

/// Speed taken off once a foot is down (`m/s²`).
const BRAKE: f32 = 3.4;
/// Share of the leg's length it reaches without going stiff.
const EASY: f32 = 0.95;
/// A foot closer than this to where it should stand stays (`m`).
const NEAR: f32 = 0.09;

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

#[derive(Clone, Copy, Debug)]
struct Foot {
    /// Ankle over the print's ball line, and the foot's turn.
    at: Vec3,
    turn: Quat,
    from: (Vec3, Quat),
    /// Seconds into the swing and how long it takes; standing when `None`.
    swing: Option<(f32, f32)>,
    /// Ankle place and heading of the print, sole flat.
    print: (Vec3, f32),
    /// Seconds since it came down.
    stood: f32,
    /// Heel up over the ball (`rad`).
    heel: f32,
    /// Only steps down under the hips.
    short: bool,
    /// Comes down just there.
    there: Option<Vec3>,
    /// Share of the swing it goes up before it goes ahead.
    wait: f32,
}

/// What throws a walking body off balance.
#[derive(Clone, Copy, Debug)]
pub struct Trip {
    /// The foot it happens to (0 = left).
    pub foot: usize,
    /// How far through its step that foot was (0..1).
    pub progress: f32,
    /// Its way down finds the ground this much deeper than meant (`m`); 0 for
    /// a foot that got caught on something.
    pub drop: f32,
    /// 0..1.
    pub strength: f32,
    /// How slow and weak the answer is: 0 fresh, 1 worn out.
    pub weak: f32,
    /// Where they mean to go on to (`m/s`).
    pub onward: Vec3,
}

/// A body that is being saved from falling.
#[derive(Clone, Copy, Debug)]
struct Saving {
    onward: Vec3,
    weak: f32,
    /// The trunk's pitch over its usual one (`rad`), and how fast it grows.
    tip: f32,
    tipping: f32,
    /// The arms' part of it.
    alarm: f32,
    /// How hard it was, and which foot.
    force: f32,
    foot: usize,
    /// The caught foot, how long it still hangs there, and is it lifted over.
    held: Option<(usize, f32, bool)>,
}

/// A body running out its speed.
#[derive(Clone, Debug)]
pub struct Runout {
    skeleton: Skeleton,
    legs: [Leg; 2],
    /// Leg length and ankle height over the sole (`m`).
    leg: f32,
    ankle: f32,
    hips: Vec3,
    velocity: Vec3,
    /// Way it goes, and way the hips face (`rad`).
    way: f32,
    facing: f32,
    turning: f32,
    ground: f32,
    feet: [Foot; 2],
    /// Joint turns it started from.
    start: Vec<Quat>,
    clock: f32,
    /// How fast it began (`m/s`).
    began: f32,
    saving: Option<Saving>,
}

impl Runout {
    /// From the pose the body is in, `velocity` as it was before the hit.
    /// `None` when the skeleton has no legs.
    #[must_use]
    pub fn new(skeleton: &Skeleton, from: &Globals, velocity: Vec3) -> Option<Self> {
        let legs = Rig::detect(skeleton)?.legs;
        let l = legs[0];
        let end = skeleton.parents.iter().position(|p| *p == Some(l.toe)).map_or(0.0, |e| skeleton.offsets[e].y);
        let facing = yaw_of(from.rot[0]);
        let flat = velocity.with_y(0.0);
        let way = if flat.length() > 0.3 { flat.x.atan2(flat.z) } else { facing };
        let start = (0..skeleton.len())
            .map(|j| match skeleton.parents[j] {
                Some(p) => (from.rot[p].inverse() * from.rot[j]).normalize(),
                None => from.rot[j],
            })
            .collect();
        let feet = legs.map(|l| {
            // A foot already up on its ball stands where its sole would.
            let (at, turn, yaw) = (from.pos[l.ankle], from.rot[l.ankle], yaw_of(from.rot[l.ankle]));
            let heel = (-(turn * Vec3::Z).y.clamp(-1.0, 1.0).asin()).max(0.0);
            let ball = skeleton.offsets[l.toe];
            let print = if heel > 0.0 { at + turn * ball - Quat::from_rotation_y(yaw) * ball } else { at };
            Foot { at, turn, from: (at, turn), swing: None, print: (print, yaw), stood: 0.0, heel, short: false, there: None, wait: 0.0 }
        });
        let ankle = -(skeleton.offsets[l.toe].y + end);
        Some(Self {
            leg: skeleton.offsets[l.knee].length() + skeleton.offsets[l.ankle].length(),
            ankle,
            hips: from.pos[0],
            velocity,
            way,
            facing,
            turning: 0.0,
            ground: feet[0].at.y.min(feet[1].at.y) - ankle,
            feet,
            start,
            clock: 0.0,
            began: flat.length(),
            saving: None,
            legs,
            skeleton: skeleton.clone(),
        })
    }

    /// From the pose the body is in when `trip` happens. The other foot
    /// stands. Go on with [`Self::step`] until [`Self::steady`].
    #[must_use]
    pub fn trip(skeleton: &Skeleton, from: &Globals, velocity: Vec3, trip: Trip) -> Option<Self> {
        let mut r = Self::new(skeleton, from, velocity)?;
        let strength = trip.strength.clamp(0.0, 1.0);
        let speed = velocity.with_y(0.0).length();
        let other = &mut r.feet[1 - trip.foot];
        other.stood = 0.2;
        r.ground = other.print.0.y - r.ankle;
        // The legs stop and the rest goes on: it turns over the foot.
        let high = (r.hips.y - r.ground).max(0.3 * r.leg);
        let hit = if trip.drop > 0.0 { 0.8 } else { 1.45 };
        let mut held = None;
        if trip.drop > 0.0 {
            let foot = &mut r.feet[trip.foot];
            foot.there = Some(foot.at - Vec3::Y * trip.drop);
            foot.swing = Some((0.0, (2.0 * trip.drop / 9.81).sqrt().clamp(0.06, 0.16)));
            r.velocity.y -= 1.2 * strength;
        } else {
            held = Some((trip.foot, 0.05 + 0.05 * strength, trip.progress < 0.6));
            r.velocity *= Vec3::new(1.0 - 0.28 * strength, 1.0, 1.0 - 0.28 * strength);
        }
        r.saving = Some(Saving { onward: trip.onward.with_y(0.0), weak: trip.weak.clamp(0.0, 1.0), tip: 0.0, tipping: hit * strength * (speed / high).min(4.5), alarm: 0.0, force: strength, foot: trip.foot, held });
        Some(r)
    }

    /// Changes where somebody who tripped wants to go on to (`m/s`).
    pub fn onward(&mut self, velocity: Vec3) {
        if let Some(s) = &mut self.saving {
            s.onward = velocity.with_y(0.0);
        }
    }

    /// How far the trunk tips forward over its usual hold (`rad`).
    #[must_use]
    pub fn tip(&self) -> f32 {
        self.saving.map_or(0.0, |s| s.tip)
    }

    /// Has balance again and goes its way: the foot that just came down, to
    /// walk on from.
    #[must_use]
    pub fn steady(&self) -> Option<usize> {
        let s = self.saving?;
        let calm = s.held.is_none() && s.tip.abs() < 0.07 && s.tipping.abs() < 0.5 && self.clock > 0.45;
        let going = (self.velocity.with_y(0.0) - s.onward).length() < 0.25 + 0.15 * s.onward.length();
        if !calm || !going {
            return None;
        }
        if s.onward.length() < 0.25 {
            return self.stands().then_some(usize::from(self.feet[1].stood < self.feet[0].stood));
        }
        (0..2).find(|&k| self.feet[k].swing.is_none() && self.feet[k].stood > 0.0 && self.feet[k].stood < 0.05)
    }

    /// Height of the ground under the hips.
    #[must_use]
    pub fn floor(&self) -> f32 {
        self.ground
    }

    /// Sole height of each foot's print, or of the way there.
    #[must_use]
    pub fn soles(&self) -> [f32; 2] {
        self.feet.map(|f| f.print.0.y - self.ankle)
    }

    /// Where the hips are.
    #[must_use]
    pub fn hips(&self) -> Vec3 {
        self.hips
    }

    #[must_use]
    pub fn velocity(&self) -> Vec3 {
        self.velocity
    }

    /// Way the hips face (`rad`, 0 = +Z, positive towards +X).
    #[must_use]
    pub fn facing(&self) -> f32 {
        self.facing
    }

    /// Something in front that `ground` doesn't show: no further that way.
    pub fn halt(&mut self) {
        self.velocity = Vec3::ZERO.with_y(self.velocity.y);
    }

    /// Seconds since it began.
    #[must_use]
    pub fn seconds(&self) -> f32 {
        self.clock
    }

    /// Both feet are down and it stands still.
    #[must_use]
    pub fn stands(&self) -> bool {
        self.velocity.with_y(0.0).length() < 0.05 && self.feet.iter().all(|f| f.swing.is_none())
    }

    /// Whether each foot, left first, is on the ground.
    #[must_use]
    pub fn planted(&self) -> [bool; 2] {
        self.feet.map(|f| f.swing.is_none() && f.stood > 0.0)
    }

    /// Where the leg starts, for a foot.
    fn socket(&self, k: usize) -> Vec3 {
        self.hips + Quat::from_rotation_y(self.facing) * self.skeleton.offsets[self.legs[k].hip]
    }

    /// Where foot `k` should stand when the hips are `ahead` seconds on.
    fn wanted(&self, k: usize, ahead: f32, lead: f32, ground: &dyn Fn(Vec3) -> f32) -> Vec3 {
        let speed = self.velocity.with_y(0.0).length();
        let side = Quat::from_rotation_y(self.way) * Vec3::X * self.skeleton.offsets[self.legs[k].hip].x.signum();
        // Side by side when it stops, near one line at a run.
        let apart = 0.115 - 0.055 * (speed / 4.0).min(1.0);
        let p = self.hips + self.velocity * (ahead + lead) + side * apart * self.leg / 0.84;
        // The whole foot goes on one side of an edge: past it, or short of it.
        let dir = Quat::from_rotation_y(self.way) * Vec3::Z;
        let floor = |by: f32| ground((p + dir * by).with_y(self.hips.y));
        let edge = |by: f32| (floor(by) - floor(0.0)).abs() > 0.05;
        let by = if edge(-0.09) { 0.11 } else if edge(0.20) { -0.14 } else { 0.0 };
        (p + dir * by).with_y(floor(by) + self.ankle)
    }

    /// On by `dt`; `ground` is the floor's height below a point.
    pub fn step(&mut self, dt: f32, ground: &dyn Fn(Vec3) -> f32) {
        self.clock += dt;
        let ball = self.skeleton.offsets[self.legs[0].toe];
        let speed = self.velocity.with_y(0.0).length();

        // Hips turn to where they go, the short way round.
        let off = wrap_pi(self.way - self.facing);
        self.turning += (off * 90.0 - self.turning * 17.0) * dt;
        self.facing = wrap_pi(self.facing + self.turning * dt);

        // Feet push back only while one is on the ground.
        let caught = self.feet.iter().any(|f| f.swing.is_none() && f.stood > 0.0);
        if let Some(s) = &mut self.saving {
            // Over the feet like a falling pole, until the legs and back
            // answer, a tenth of a second later.
            let awake = smooth((self.clock - 0.07 - 0.06 * s.weak) / 0.08) * if caught { 1.0 } else { 0.35 };
            let (stiff, calm) = (62.0 - 26.0 * s.weak, 13.5 - 4.0 * s.weak);
            s.tipping += (6.0 * s.tip - awake * (stiff * s.tip + calm * s.tipping)) * dt;
            s.tip = (s.tip + s.tipping * dt).clamp(-0.2, 1.1);
            // Arms fly up before anybody knows how bad it is.
            let start = s.force * smooth((self.clock - 0.05) / 0.06) * (1.0 - smooth((self.clock - 0.28) / 0.30));
            let alarm = (s.tip / 0.28).clamp(0.0, 1.0).max(start);
            s.alarm += (alarm - s.alarm) * (dt / if alarm > s.alarm { 0.09 } else { 0.22 }).min(1.0);
            // Tipping hurries it along; feet on the ground make it so.
            let ahead = Quat::from_rotation_y(self.way) * Vec3::Z;
            let want = s.onward + ahead * 1.6 * s.tip.max(0.0);
            let off = want - self.velocity.with_y(0.0);
            if caught {
                self.velocity += off.clamp_length_max(4.5 * dt);
            }
            let flat = self.velocity.with_y(0.0);
            if flat.length() > 0.3 {
                self.way = flat.x.atan2(flat.z);
            }
        } else if caught {
            let flat = self.velocity.with_y(0.0);
            let left = (speed - BRAKE * dt * (0.35 + 0.65 * (speed / 1.5).min(1.0))).max(0.0);
            let slowed = flat.normalize_or_zero() * left;
            self.velocity = slowed.with_y(self.velocity.y);
        }
        // A wall in front ends it.
        let ahead = self.hips + self.velocity.with_y(0.0).normalize_or_zero() * 0.35;
        if ground(ahead) > self.ground + 0.65 * self.leg {
            self.velocity = Vec3::ZERO.with_y(self.velocity.y);
        }
        let below = ground(self.hips + self.velocity * 0.12);
        self.ground += (below - self.ground) * (dt / 0.09).min(1.0);
        // The weight rides on springy legs, lower the faster it runs.
        let tall = self.ground + self.ankle + 0.05 * self.leg / 0.84 + self.leg * (0.965 - 0.045 * (speed / 4.0).min(1.0));
        let w = 13.0;
        self.velocity.y += ((tall - self.hips.y) * w * w - 1.5 * w * self.velocity.y) * dt;
        self.velocity.y = self.velocity.y.clamp(-3.0, 1.5);
        self.hips += self.velocity * dt;

        let reach = self.leg * EASY;
        for k in 0..2 {
            let other = self.feet[1 - k];
            let socket = self.socket(k);
            let speed = self.velocity.with_y(0.0).length();
            let mut foot = self.feet[k];
            if let Some(s) = self.saving.as_mut()
                && let Some((_, left, over)) = s.held.filter(|h| h.0 == k)
            {
                // Hangs on what caught it while the body goes on.
                s.held = Some((k, left - dt, over));
                if left - dt <= 0.0 {
                    s.held = None;
                    foot.from = (foot.at, foot.turn);
                    if over {
                        foot.swing = Some((0.0, (0.40 - 0.03 * speed).clamp(0.26, 0.40)));
                        foot.wait = 0.28;
                    } else {
                        let down = foot.at - Quat::from_rotation_y(self.way) * Vec3::Z * 0.02;
                        foot.there = Some(down.with_y(ground(down.with_y(self.hips.y)) + self.ankle));
                        foot.swing = Some((0.0, 0.10));
                    }
                }
                self.feet[k] = foot;
                continue;
            }
            if let Some((t, whole)) = foot.swing {
                let t = t + dt;
                let lead = if foot.short { 0.05 } else { (0.55 * whole).min(0.40 * self.leg / speed.max(0.1)) };
                let to = foot.there.unwrap_or_else(|| self.wanted(k, (whole - t).max(0.0), lead, ground));
                let s = t / whole;
                // Up first, then ahead: over the edge before it gets there.
                let lift = if foot.there.is_some() { 0.0 } else { (0.07 + 0.030 * speed.min(4.0)) * (std::f32::consts::PI * s.min(1.0)).sin() };
                let go = smooth((s - foot.wait) / (1.0 - foot.wait));
                let climb = if to.y > foot.from.0.y { smooth(s * 1.9) } else { smooth(s * 1.6 - 0.6) };
                foot.at = foot.from.0.lerp(to, go);
                // Round the standing leg, not through it.
                let out = Quat::from_rotation_y(self.way) * Vec3::X * self.skeleton.offsets[self.legs[k].hip].x.signum();
                let beside = (foot.at - self.hips).dot(out);
                foot.at += out * (0.10 - beside).clamp(0.0, 0.12) * (std::f32::consts::PI * s.min(1.0)).sin();
                foot.at.y = foot.from.0.y + (to.y - foot.from.0.y) * climb + lift;
                // Toes trail, then come up to meet the ground.
                let run = (speed / 3.0).min(1.0);
                let pitch = if foot.short { 0.25 } else { 0.55 } * run * (1.0 - smooth(s * 1.8)) * smooth(s * 6.0) - 0.20 * run * smooth(s * 2.0 - 1.0);
                let out = 0.12 * self.skeleton.offsets[self.legs[k].hip].x.signum();
                let flat = Quat::from_rotation_y(self.way + out);
                foot.turn = foot.from.1.slerp(flat * Quat::from_rotation_x(pitch), smooth(s * 1.7));
                foot.swing = Some((t, whole));
                if t >= whole {
                    foot = Foot { at: to, turn: foot.turn, swing: None, print: (to, self.way + out), stood: dt, heel: 0.0, there: None, wait: 0.0, ..foot };
                    // The knees take it.
                    self.velocity.y -= 0.22 * speed.min(3.0);
                }
                self.feet[k] = foot;
                continue;
            }
            // Standing: flat down quickly, the heel up when the leg runs out.
            let came = foot.stood > 0.0;
            if came {
                foot.stood += dt;
                let (at, yaw) = foot.print;
                let flat = Quat::from_rotation_y(yaw);
                let heel = heel_up(socket, at, flat * ball, reach);
                foot.heel += (heel - foot.heel).clamp(-9.0 * dt, 9.0 * dt);
                let turn = heel_turn(flat * ball, foot.heel) * flat;
                foot.turn = foot.turn.slerp(turn, (dt / 0.022).min(1.0));
                foot.at = at + flat * ball - turn * ball;
            }
            // Time to lift it?
            let first = Quat::from_rotation_y(self.way) * Vec3::Z;
            let front = !came && {
                let (a, b) = (foot.at.dot(first), self.feet[1 - k].from.0.dot(first));
                a > b || (a == b && k == 0)
            };
            let behind = (self.hips - foot.at).dot(Quat::from_rotation_y(self.way) * Vec3::Z);
            let home = self.wanted(k, 0.0, 0.0, ground);
            let misplaced = home.with_y(0.0).distance(foot.at.with_y(0.0)) > NEAR || wrap_pi(foot.print.1 - self.way).abs() > 0.5;
            let stretched = foot.at.distance(socket) > self.leg * 1.02 && behind > 0.0;
            let other_down = other.swing.is_none() && other.stood > 0.0;
            let go = if came {
                (other_down && behind > -0.05 && (speed > 0.25 || misplaced) && foot.stood >= other.stood) || stretched || (other_down && misplaced && speed <= 0.25 && foot.stood > 0.12)
            } else {
                // Off whatever stopped. The front foot steps down under the
                // weight as it comes over, the back one swings past it.
                front || other_down || self.clock > 0.06 + 0.10 * (1.0 - (speed / 2.0).min(1.0))
            };
            if go {
                let whole = if came {
                    (0.36 - 0.035 * speed).clamp(0.20, 0.36)
                } else if front {
                    (0.25 - 0.022 * speed).clamp(0.14, 0.25)
                } else {
                    (0.38 - 0.022 * speed).clamp(0.25, 0.38)
                };
                foot.short = !came && front;
                foot.from = (foot.at, foot.turn);
                foot.swing = Some((0.0, whole));
            }
            self.feet[k] = foot;
        }
        // A standing leg holds the hips no further than it is long.
        for k in 0..2 {
            let f = self.feet[k];
            if f.swing.is_none() && f.stood > 0.0 {
                let d = f.at - self.socket(k);
                let flat = d.with_y(0.0).length();
                let most = self.leg * 0.995;
                if d.length() > most && flat < most {
                    let over = -d.y - (most * most - flat * flat).sqrt();
                    self.hips.y -= over.min(1.6 * dt);
                    self.velocity.y = self.velocity.y.min(0.0);
                }
            }
        }
    }

    /// The whole body in world space.
    #[must_use]
    pub fn pose(&self) -> Globals {
        let sk = &self.skeleton;
        let speed = self.velocity.with_y(0.0).length();
        let pace = (speed / 4.0).min(1.0);
        // Thrown forward at first, then upright, leaning back a little to brake.
        let (fright, lean) = match self.saving {
            Some(s) => (s.alarm, 0.05 + 0.10 * pace + s.tip),
            None => {
                let fright = (-self.clock / 0.45).exp() * (self.began / 3.5).min(1.0);
                (fright, 0.10 + 0.16 * pace + 0.38 * fright)
            }
        };
        // A look down at what it was, once the neck has held the head still
        // through the blow.
        let glance = self.saving.map_or(0.0, |s| s.force * smooth((self.clock - 0.15) / 0.2) * (1.0 - smooth((self.clock - 0.6) / 0.35)));
        // The arm across from the caught foot reaches ahead, the other out.
        let cross = |k: usize| self.saving.map_or(0.0, |s| if s.foot == k { -fright } else { fright });
        let ahead = Quat::from_rotation_y(self.way) * Vec3::Z;
        // Each hand swings with the other foot.
        let stride = [0, 1].map(|k| ((self.feet[1 - k].at - self.hips).dot(ahead) / 0.5).clamp(-1.0, 1.0));
        let twist = 0.22 * (stride[1] - stride[0]) * 0.5;
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        rot[0] = Quat::from_rotation_y(self.facing - twist * 0.4) * Quat::from_rotation_x(lean * 0.45);
        let mut set = |name: &str, q: Quat| {
            if let Some(j) = sk.find(&[name]) {
                rot[j] = q;
            }
        };
        let breath = 0.02 * (self.clock * 5.0).sin();
        for name in ["Spine1", "Spine2", "Chest"] {
            set(name, Quat::from_rotation_y(twist * 0.5) * Quat::from_rotation_x(lean * 0.24 + breath * 0.4));
        }
        for name in ["Neck1", "Neck2", "Head"] {
            set(name, Quat::from_rotation_x(-lean * 0.22 + 0.10 * fright + 0.13 * glance));
        }
        for (k, (word, x)) in [("Left", 1.0f32), ("Right", -1.0)].into_iter().enumerate() {
            let out = 0.20 + 0.16 * pace + 0.75 * fright - 0.18 * cross(k);
            let swing = (0.18 + 0.45 * pace) * stride[k] + 0.25 * fright + 0.35 * cross(k);
            let elbow = 0.35 + 0.75 * pace;
            // Down from the T-pose, then forward and back.
            let down = Quat::from_rotation_x(-swing) * Quat::from_rotation_z(-x * (std::f32::consts::FRAC_PI_2 - out));
            set(&format!("{word}Arm"), down);
            set(&format!("{word}ForeArm"), Quat::from_rotation_y(-x * elbow));
            set(&format!("{word}Leg"), Quat::from_rotation_x(-0.35));
            set(&format!("{word}Shin"), Quat::from_rotation_x(0.6));
        }
        // Out of the pose it was in, joint by joint.
        let blend = smooth(self.clock / 0.34);
        // Startled arms are the quickest thing about anybody.
        let arms = if self.saving.is_some() { smooth(self.clock / 0.24) } else { blend };
        if blend < 1.0 {
            for (j, (q, was)) in rot.iter_mut().zip(&self.start).enumerate() {
                // The hips turn by themselves already.
                let k = if j == 0 { smooth(self.clock / 0.22) } else if sk.names[j].contains("Arm") { arms } else { blend };
                *q = was.slerp(*q, k);
            }
        }
        let mut g = Globals::default();
        sk.fk(self.hips, &rot, &mut g);
        for (k, leg) in self.legs.into_iter().enumerate() {
            let f = self.feet[k];
            // A leg gives before it is straight, so the knee never snaps.
            let way = f.at - g.pos[leg.hip];
            let held = soft_limit(way.length(), EASY * self.leg, (0.995 - EASY) * self.leg);
            let at = g.pos[leg.hip] + way.normalize_or(Vec3::NEG_Y) * held;
            two_bone(sk, &mut rot, &mut g, self.hips, leg, at);
            rot[leg.ankle] = (g.rot[leg.knee].inverse() * f.turn).normalize();
            // Toes stay flat while the heel is up.
            rot[leg.toe] = Quat::from_rotation_x(if f.swing.is_none() { -f.heel } else { 0.0 });
            sk.fk(self.hips, &rot, &mut g);
        }
        g
    }

    /// This one and `next`, a step later, `t` of the way across.
    #[must_use]
    pub fn between(&self, next: &Self, t: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        let mut r = self.clone();
        r.hips = self.hips.lerp(next.hips, t);
        r.velocity = self.velocity.lerp(next.velocity, t);
        r.facing = self.facing + wrap_pi(next.facing - self.facing) * t;
        r.clock = mix(self.clock, next.clock);
        for (a, b) in r.feet.iter_mut().zip(&next.feet) {
            a.at = a.at.lerp(b.at, t);
            a.turn = a.turn.slerp(b.turn, t);
            a.heel = mix(a.heel, b.heel);
        }
        r
    }
}
