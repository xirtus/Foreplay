// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Playing soccer with a real ball ([`crate::ball`]).
//!
//! The ball rolls by itself. A foot changes that only at the moment it meets
//! it, on its skin, moving the way the ball then goes: a dribble is a run
//! whose steps go through the ball, a pass or a shot is planned back from the
//! moment of contact, so the standing foot comes down beside where the ball
//! will be. Whether it gets where it should is up to
//! [`Footballer::skill`].
//!
//! ```
//! use bevy_math::Vec3;
//! use foreplay_motion::ball::{Ball, Make};
//! use foreplay_motion::duo::Build;
//! use foreplay_motion::soccer::{Footballer, Playing, Want};
//! let mut me = Footballer::new(Build::plain(1.8), Vec3::ZERO, 0.0, 0.9, 1);
//! let mut ball = Ball::of(Make::SOCCER, Vec3::new(0.1, 0.11, 1.5));
//! let mut now = Playing::default();
//! let mut kicked = false;
//! for _ in 0..240 {
//!     let want = if kicked { Want::Watch } else { Want::Pass(Vec3::new(3.0, 0.0, 12.0)) };
//!     me.step(1.0 / 60.0, want, &mut ball, true, &[], &mut now);
//!     kicked |= now.kicked;
//! }
//! assert!(kicked && ball.at.distance(Vec3::new(3.0, 0.1, 12.0)) < 3.0);
//! ```

use crate::ball::{Ball, GRAVITY, Goal, Touch};
use crate::duo::{Build, Fingers};
use crate::limbs::One;
use crate::skeleton::{Globals, wrap_pi};
use crate::strides::{ANKLE, Act, Hold, Knot, Legs, Print, Sole, hermite};
use bevy_math::{Quat, Vec2, Vec3};

/// What somebody means to do.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Want {
    /// Stands or steps where they are and follows the ball with the eyes.
    #[default]
    Watch,
    /// Runs without the ball, at this velocity.
    Run(Vec3),
    /// Stops a ball that comes, or goes and gets one that does not.
    Take,
    /// Takes the ball along at this velocity.
    Dribble(Vec3),
    /// Along the ground, to be taken at this place.
    Pass(Vec3),
    /// Hard, through this point in the air.
    Shoot(Vec3),
}

/// The part of a foot that meets the ball.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Laces,
    /// The front of it, for a nudge.
    Front,
    Inside,
    Outside,
}

/// Which way is up, for vectors that are a place on a foot.
fn yaw_of(d: Vec3) -> f32 {
    d.x.atan2(d.z)
}

impl Part {
    /// Where on the foot, from the ankle, and the way it faces there.
    fn spot(self, s: f32) -> (Vec3, Vec3) {
        let (at, n) = match self {
            Self::Laces => (Vec3::new(0.0, -0.015, 0.085), Vec3::new(0.0, 0.82, 0.57)),
            Self::Front => (Vec3::new(0.0, -0.040, 0.150), Vec3::new(0.0, 0.50, 0.87)),
            Self::Inside => (Vec3::new(-0.045 * s, -0.025, 0.055), Vec3::X * -s),
            Self::Outside => (Vec3::new(0.047 * s, -0.035, 0.085), Vec3::X * s),
        };
        (at, n.normalize())
    }

    /// How a foot lies on a ball to send it along `d`.
    fn on(self, foot: usize, d: Vec3, ball: Vec3, radius: f32, size: f32) -> Sole {
        let s = if foot == 0 { 1.0 } else { -1.0 };
        let (at, n) = self.spot(s);
        let flat = d.with_y(0.0).normalize_or(Vec3::Z);
        let turn = match self {
            Self::Laces | Self::Front => Quat::from_rotation_y(yaw_of(flat)) * Quat::from_rotation_x(n.y.atan2(n.z) - 0.10),
            Self::Inside => Quat::from_rotation_y(yaw_of(flat.cross(Vec3::Y) * -s)) * Quat::from_rotation_x(-0.12),
            Self::Outside => Quat::from_rotation_y(yaw_of(flat.cross(Vec3::Y) * s)) * Quat::from_rotation_x(0.30),
        };
        let toe = if self == Self::Laces { -0.15 } else { 0.0 };
        Sole { ankle: ball - turn * n * radius - turn * at * size, turn, toe }
    }

    /// The easiest one to send a ball along `d` for somebody who faces `yaw`.
    fn easiest(foot: usize, d: Vec3, yaw: f32) -> (Self, f32) {
        let s = if foot == 0 { 1.0 } else { -1.0 };
        let flat = d.with_y(0.0).normalize_or(Vec3::Z);
        let out = |z: Vec3| wrap_pi(yaw_of(z) - yaw) * s;
        [(Self::Front, out(flat), 0.0), (Self::Inside, out(flat.cross(Vec3::Y) * -s), 0.12), (Self::Outside, out(flat.cross(Vec3::Y) * s), 0.12)]
            .map(|(p, o, c)| (p, (o - 0.12).abs() + c))
            .into_iter()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((Self::Front, 0.0))
    }
}

/// A foot is on its way to the ball.
#[derive(Clone, Copy, Debug)]
struct Coming {
    foot: usize,
    part: Part,
    left: f32,
    velocity: Vec3,
    spin: Vec3,
    kick: bool,
}

/// Somebody at this moment.
#[derive(Clone, Debug, Default)]
pub struct Playing {
    /// In the world.
    pub body: Globals,
    pub fingers: [Fingers; 2],
    /// The foot (0 left, 1 right) that met the ball just now.
    pub touched: Option<usize>,
    /// It was the pass or the shot that was asked for.
    pub kicked: bool,
}

/// Somebody who plays.
#[derive(Clone)]
pub struct Footballer {
    one: One,
    legs: Legs,
    /// From 0 (all over the place) to 1 (hardly misses).
    pub skill: f32,
    /// How fast they run flat out, m/s.
    pub fast: f32,
    /// The better foot: 0 left, 1 right.
    pub foot: usize,
    seed: u32,
    kicks: u32,
    coming: Option<Coming>,
    /// Since the last touch.
    since: f32,
    off: f32,
}

/// Where the ankle of the kicking leg is from the hips at some moment before or after the ball,
/// in leg lengths: ahead, out to its side, and off the floor. The foot points down and out so
/// much, radians.
struct Way {
    t: f32,
    fore: f32,
    side: f32,
    high: f32,
    down: f32,
    out: f32,
}

const fn way(t: f32, [fore, side, high]: [f32; 3], [down, out]: [f32; 2]) -> Way {
    Way { t, fore, side, high, down, out }
}

/// From the hip to the ankle, for somebody of size 1.
const LEG: f32 = 0.843;
/// When the foot comes off the floor before the ball, and when all is over after it, seconds.
const LIFT: f32 = 0.33;
const WHOLE: f32 = 0.44;
/// How far back they lean at a shot.
const BACK: f32 = -0.40;

/// The middle of six hard shots of two players in motion capture (CMU Graphics Lab, subjects 10
/// and 11, free for any use).
const SHOT: [Way; 7] = [
    way(-0.264, [-0.58, -0.05, 0.20], [0.70, 0.50]),
    way(-0.198, [-0.79, -0.02, 0.38], [1.10, 0.50]),
    way(-0.132, [-0.79, 0.09, 0.56], [1.40, 0.45]),
    way(-0.066, [-0.57, 0.32, 0.39], [1.35, 0.35]),
    way(0.066, [0.58, 0.41, 0.20], [0.70, 0.10]),
    way(0.132, [0.67, 0.08, 0.33], [0.35, 0.0]),
    way(0.231, [0.38, -0.12, 0.16], [0.20, 0.0]),
];
const SHOT_HIT: (f32, f32) = (0.11, 0.55);
/// One pass with the inside of the foot, of the same.
const PASS: [Way; 5] = [
    way(-0.264, [-0.51, 0.07, 0.12], [0.60, 0.45]),
    way(-0.165, [-0.41, 0.10, 0.22], [0.60, 0.80]),
    way(-0.066, [-0.14, 0.11, 0.15], [0.20, 1.20]),
    way(0.066, [0.33, 0.11, 0.04], [-0.10, 1.20]),
    way(0.165, [0.30, 0.08, 0.05], [0.0, 0.60]),
];
const PASS_HIT: (f32, f32) = (0.12, 0.11);

pub(crate) fn chance(seed: u32, n: u32) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B1) ^ n.wrapping_mul(0x85EB_CA6B);
    let mut sum = 0.0;
    for _ in 0..6 {
        x = (x ^ (x >> 15)).wrapping_mul(0xC2B2_AE35);
        x ^= x >> 13;
        sum += x as f32 / u32::MAX as f32 - 0.5;
    }
    sum * std::f32::consts::SQRT_2
}

/// How a ball leaves so that it rolls to `to` and gets there at `speed`.
#[must_use]
pub fn pass(ball: &Ball, to: Vec3, speed: f32) -> Vec3 {
    let floor = ball.at.y - ball.make.radius;
    let way = (to - ball.at).with_y(0.0);
    let far = way.length();
    let ahead = way.normalize_or(Vec3::Z);
    // The slowest one that is still that fast there.
    let there = |v: f32| {
        let mut b = Ball { velocity: ahead * v, spin: Vec3::Y.cross(ahead) * (v / ball.make.radius), ..*ball };
        for _ in 0..240 {
            if (b.at - ball.at).dot(ahead) >= far {
                return b.velocity.length();
            }
            b.step(1.0 / 40.0, floor, None);
        }
        0.0
    };
    let (mut a, mut b) = (0.5, 30.0);
    for _ in 0..12 {
        let m = 0.5 * (a + b);
        if there(m) < speed { a = m } else { b = m }
    }
    ahead * b
}

/// How a ball leaves with `speed` so that it flies through `to`, bending with
/// `spin` on the way.
#[must_use]
pub fn drive(ball: &Ball, to: Vec3, speed: f32, spin: Vec3) -> Vec3 {
    let floor = ball.at.y - ball.make.radius;
    let far = (to - ball.at).with_y(0.0).length();
    let ahead = (to - ball.at).with_y(0.0).normalize_or(Vec3::Z);
    let mut aim = to;
    let mut v = Vec3::ZERO;
    for _ in 0..8 {
        let way = aim - ball.at;
        // The flat one of the two arcs, or as far as it goes.
        let (x, y, g) = (way.with_y(0.0).length().max(0.1), way.y, GRAVITY);
        let root = (speed.powi(4) - g * (g * x * x + 2.0 * y * speed * speed)).max(0.0).sqrt();
        let up = ((speed * speed - root) / (g * x)).atan().clamp(0.0, 0.8);
        v = way.with_y(0.0).normalize_or(ahead) * (speed * up.cos()) + Vec3::Y * (speed * up.sin());
        let mut b = Ball { velocity: v, spin, ..*ball };
        for _ in 0..600 {
            let was = b.at;
            b.step(1.0 / 120.0, floor, None);
            let (p, q) = ((was - ball.at).dot(ahead), (b.at - ball.at).dot(ahead));
            if q >= far {
                aim += (to - was.lerp(b.at, (far - p) / (q - p).max(1e-4))) * 0.9;
                break;
            }
        }
    }
    v
}

impl Footballer {
    #[must_use]
    pub fn new(build: Build, at: Vec3, yaw: f32, skill: f32, seed: u32) -> Self {
        let mut one = One::new(build);
        one.calm = true;
        let legs = Legs::new(at, yaw, one.build.size);
        Self { one, legs, skill, fast: 6.0, foot: usize::from(!seed.is_multiple_of(5)), seed, kicks: 0, coming: None, since: 9.0, off: 0.0 }
    }

    /// Where on the ground they are, their heading and their velocity.
    #[must_use]
    pub fn place(&self) -> (Vec3, f32, Vec3) {
        (self.legs.at, self.legs.yaw, self.legs.velocity)
    }

    /// Puts them somewhere else, or on ground of another height.
    pub fn move_to(&mut self, at: Vec3) {
        self.legs.at = at;
        self.legs.reset_give();
    }

    /// Whether they are in the middle of a kick or of stopping the ball.
    #[must_use]
    pub fn busy(&self) -> bool {
        self.legs.acts().is_some() || self.coming.is_some_and(|c| c.kick)
    }

    /// Whether the ball is at their feet.
    #[must_use]
    pub fn has(&self, ball: &Ball) -> bool {
        let d = ball.at - self.legs.at;
        d.y < 0.5 && d.with_y(0.0).length() < 1.1 && (ball.velocity - self.legs.velocity).with_y(0.0).length() < 2.2
    }

    /// How far the ball was from the foot when they last met, metres.
    #[must_use]
    pub fn miss(&self) -> f32 {
        self.off
    }

    /// `dt` seconds later. The ball is stepped here: with several people
    /// around one ball, `ours` is `true` for one of them only.
    pub fn step(&mut self, dt: f32, want: Want, ball: &mut Ball, ours: bool, goals: &[Goal], out: &mut Playing) -> Touch {
        out.touched = None;
        out.kicked = false;
        self.since += dt;
        if self.legs.acts().is_none() {
            self.go(dt, want, ball);
        }
        self.look(want, ball);
        self.legs.step(dt);
        let floor = self.legs.at.y;
        let mut touch = Touch::default();
        let mut left = dt;
        if let Some(c) = &mut self.coming {
            c.left -= dt;
            if !c.kick && self.legs.acts().is_none() {
                let (b, d, size) = (*ball, c.velocity - ball.velocity, self.one.build.size);
                let c0 = *c;
                match self.legs.follow(c.foot, |left| c0.part.on(c0.foot, d.normalize_or(c0.velocity), b.later(left + dt, floor).at, b.make.radius, size)) {
                    // As seen after the coming step of the legs.
                    Some(left) => c.left = left,
                    None => c.left = c.left.min(0.0),
                }
            }
            if c.left <= 0.0 {
                let c = *c;
                self.coming = None;
                let before = (dt + c.left).max(0.0);
                if ours {
                    touch |= ball.step_among(before, floor, goals);
                }
                left = dt - before;
                self.off = self.gap(&c, ball, left);
                if self.off < 0.10 {
                    (ball.velocity, ball.spin) = (c.velocity, c.spin);
                    out.touched = Some(c.foot);
                    out.kicked = c.kick;
                    self.since = 0.0;
                    self.kicks += 1;
                }
            }
        }
        if ours {
            touch |= ball.step_among(left, floor, goals);
        }
        self.legs.pose(dt, &self.one, &mut out.body);
        let run = (self.legs.velocity.length() / 4.0).min(1.0);
        out.fingers = [Fingers { curl: 0.28 + 0.35 * run, ..Fingers::default() }; 2];
        touch
    }

    /// From the ball to the part of the foot that should be on it, at the
    /// moment they met, `left` seconds before now.
    fn gap(&self, c: &Coming, ball: &Ball, left: f32) -> f32 {
        let s = if c.foot == 0 { 1.0 } else { -1.0 };
        let (at, n) = c.part.spot(s);
        let sole = self.legs.sole(c.foot);
        let there = sole.ankle - self.legs.foot_speed(c.foot) * left + sole.turn * (at * self.one.build.size + n * ball.make.radius);
        there.distance(ball.at)
    }

    fn look(&mut self, want: Want, ball: &Ball) {
        let near = ball.at.distance(self.legs.at) < 2.5;
        // Up from the ball between touches, down to it for a kick.
        self.legs.gaze = match want {
            Want::Dribble(v) if near && self.since > 0.05 && self.since < 0.40 => self.legs.at + v.normalize_or(Vec3::Z) * 7.0 + Vec3::Y * 1.0,
            Want::Pass(p) | Want::Shoot(p) if self.legs.acts().is_none() && ball.at.distance(self.legs.at) > 1.6 && (self.since * 0.7).fract() < 0.35 => p.with_y(p.y.max(1.0)),
            Want::Run(v) if !near => self.legs.at + v.normalize_or(Vec3::Z) * 6.0 + Vec3::Y * 1.4,
            _ => ball.at,
        };
    }

    /// Goes for `wish` and turns to `face`, as fast as legs can change that.
    fn steer(&mut self, dt: f32, wish: Vec3, face: f32) {
        let l = &mut self.legs;
        let wish = wish.with_y(0.0).clamp_length_max(self.fast);
        let change = wish - l.velocity;
        // Slowing down is quicker than getting going.
        let most = if change.dot(l.velocity) < 0.0 { 7.5 } else { 5.5 };
        l.velocity += (change * (9.0 * dt).min(1.0)).clamp_length_max(most * dt);
        let turn = wrap_pi(face - l.yaw);
        let most = 7.0 - 0.6 * l.velocity.length();
        l.yaw = wrap_pi(l.yaw + (turn * (9.0 * dt).min(1.0)).clamp(-most * dt, most * dt));
    }

    /// Without a kick under way: where to, and what the next step does.
    fn go(&mut self, dt: f32, want: Want, ball: &Ball) {
        let me = self.legs.at;
        let to_ball = (ball.at - me).with_y(0.0);
        self.legs.low += (match want {
            Want::Watch => 0.012,
            Want::Take => 0.05,
            Want::Dribble(_) => 0.045,
            _ => 0.02,
        } - self.legs.low)
            * (5.0 * dt).min(1.0);
        match want {
            Want::Watch => self.steer(dt, Vec3::ZERO, if to_ball.length() > 0.3 { yaw_of(to_ball) } else { self.legs.yaw }),
            Want::Run(v) => {
                let face = if v.length() > 0.4 { yaw_of(v) } else { yaw_of(to_ball) };
                self.steer(dt, v, face);
            }
            Want::Take => self.take(dt, ball),
            Want::Dribble(v) => self.dribble(dt, v, ball),
            Want::Pass(p) => self.kick(dt, p, false, ball),
            Want::Shoot(p) => self.kick(dt, p, true, ball),
        }
    }

    /// Runs with the ball: the legs follow it, and the steps that come near
    /// it send it on.
    fn dribble(&mut self, dt: f32, v: Vec3, ball: &Ball) {
        let size = self.one.build.size;
        let (me, speed) = (self.legs.at, v.length());
        let ahead = v.normalize_or(Quat::from_rotation_y(self.legs.yaw) * Vec3::Z);
        let off = (ball.at - me).with_y(0.0);
        if off.length() > 1.7 * size {
            // It got away: after it, to a step behind it.
            let soon = ball.later((off.length() / self.fast.max(1.0)).min(1.0), me.y);
            let to = (soon.at - me).with_y(0.0) - ahead * (0.35 * size);
            let wish = to.normalize_or(ahead) * (2.2 * to.length()).min(self.fast) + ball.velocity.with_y(0.0) * 0.4;
            self.steer(dt, wish, yaw_of(to));
            return;
        }
        if off.dot(ahead) < 0.10 * size && ball.velocity.dot(ahead) < 0.8 * speed {
            // Past it: round it, and on from behind.
            let left_of = Vec3::Y.cross(ahead);
            let side = if off.dot(left_of) > 0.0 { -1.0 } else { 1.0 };
            let to = off + left_of * (0.35 * side * size) - ahead * (0.5 * size);
            self.steer(dt, to.normalize_or(ahead) * (3.0 * to.length()).min(2.4), yaw_of(ahead));
            return;
        }
        // To where the ball lies before the feet.
        let place = off - ahead * (0.44 * size);
        let along = place.dot(ahead);
        let aside = place - ahead * along;
        // Not so fast while the ball is off to one side.
        let clear = 1.0 - (aside.length() / (0.9 * size)).min(0.7);
        let wish = ball.velocity.with_y(0.0) * 0.25 + v * (0.75 * clear) + ahead * (2.6 * along).clamp(-0.45 * speed, 1.6) + aside * 5.0;
        let face = yaw_of((ahead * speed.max(0.8) + off * 0.5).normalize_or(ahead));
        self.steer(dt, wish, face);
        if self.coming.is_some() || speed < 0.1 {
            return;
        }
        let mut best: Option<(f32, usize, f32, Part, Vec3, Sole)> = None;
        for foot in 0..2 {
            if self.legs.stands(foot) {
                continue;
            }
            for i in 0..8 {
                let u = 0.45 + 0.055 * i as f32;
                let after = self.legs.swings_in(foot, u);
                if after < 0.055 {
                    continue;
                }
                let b = ball.later(after, me.y);
                if b.at.y > me.y + 0.35 {
                    continue;
                }
                let new = self.nudge(&b, v, after);
                let push = new - b.velocity.with_y(0.0);
                // Not worth a touch yet.
                let need = push.length();
                if need < 0.35 && self.since < 1.2 {
                    continue;
                }
                let d = push.normalize_or(ahead);
                let (part, twist) = Part::easiest(foot, d, self.legs.yaw);
                let sole = part.on(foot, d, b.at, b.make.radius, size);
                let hips = me + self.legs.velocity * after;
                let rel = Quat::from_rotation_y(-self.legs.yaw) * (sole.ankle - hips);
                let s = if foot == 0 { 1.0 } else { -1.0 };
                let side = rel.x * s;
                if rel.z > 0.52 * size || rel.z < -0.14 * size || !(-0.12..0.46).contains(&(side / size)) || twist > 1.1 {
                    continue;
                }
                let cost = (rel.z / size - 0.24).abs() + 0.6 * (side / size - 0.10).abs() + 0.5 * twist - 0.15 * need.min(2.0);
                if best.as_ref().is_none_or(|o| cost < o.0) {
                    best = Some((cost, foot, after, part, new, sole));
                }
            }
        }
        let Some((_, foot, after, part, new, sole)) = best else { return };
        let push = (new - ball.velocity).with_y(0.0);
        // The foot goes a little faster than what it pushes along.
        let through = new + push.normalize_or(ahead) * 0.8;
        if self.legs.touch(foot, after, sole, through.with_y(0.25)) {
            self.coming = Some(Coming { foot, part, left: after, velocity: new, spin: Vec3::Y.cross(new) / ball.make.radius, kick: false });
        }
    }

    /// How the ball should go on from `b` so that it is before the feet
    /// again a few steps later.
    fn nudge(&self, b: &Ball, v: Vec3, after: f32) -> Vec3 {
        let size = self.one.build.size;
        let speed = v.length();
        let ahead = v.normalize_or(Vec3::Z);
        // The faster they go, the longer it is let run.
        let takes = 0.62 + 0.10 * speed.min(6.0);
        let at = self.legs.at + self.legs.velocity * after;
        let there = at + (self.legs.velocity * 0.3 + v * 0.7) * takes + ahead * ((0.44 + 0.03 * speed) * size);
        let way = (there - b.at).with_y(0.0) / takes;
        let slow = b.make.roll + b.make.creep * way.length();
        let miss = Vec3::new(chance(self.seed, 3 * self.kicks), 0.0, chance(self.seed, 3 * self.kicks + 1)) * (0.45 * (1.0 - self.skill));
        way + way.normalize_or(ahead) * (0.5 * slow * takes) + miss
    }

    /// Gets behind the ball and stops it.
    fn take(&mut self, dt: f32, ball: &Ball) {
        let size = self.one.build.size;
        let me = self.legs.at;
        let rolls = ball.velocity.with_y(0.0);
        let off = (ball.at - me).with_y(0.0);
        let comes = rolls.length() > 1.0 && (me - ball.at).with_y(0.0).dot(rolls) > 0.0;
        if !comes {
            // To where it will be, facing it.
            let soon = ball.later((off.length() / self.fast.max(1.0)).min(1.2), me.y);
            let to = (soon.at - me).with_y(0.0);
            let go = to - to.normalize_or(Vec3::Z) * (0.42 * size);
            let wish = go.normalize_or(Vec3::Z) * (2.4 * go.length()).min(self.fast) + rolls * 0.6;
            self.steer(dt, wish, yaw_of(to));
            return;
        }
        let way = rolls.normalize_or(Vec3::Z);
        // Into its line, and a little towards it.
        let aside = off - way * off.dot(way);
        let left = -off.dot(way);
        let wish = aside * 5.0 - way * if left > 5.0 { 1.0 } else { 0.0 };
        self.steer(dt, wish, yaw_of(-way));
        if self.coming.is_some() || aside.length() > 0.45 * size {
            return;
        }
        // Which foot, and when the ball gets to it.
        let s = |foot: usize| if foot == 0 { 1.0 } else { -1.0 };
        let left_of = Quat::from_rotation_y(yaw_of(-way)) * Vec3::X;
        let foot = if aside.length() < 0.06 { self.foot } else { usize::from(aside.dot(left_of) < 0.0) };
        if !self.legs.stands(1 - foot) {
            return;
        }
        for i in 0..14 {
            let after = 0.24 + 0.02 * i as f32;
            let b = ball.later(after, me.y);
            let hips = me + self.legs.velocity * (0.5 * after);
            let gone = (hips - b.at).with_y(0.0).dot(way);
            if gone > 0.46 * size {
                continue;
            }
            if i == 0 && gone < 0.25 * size || b.at.y > me.y + 0.3 {
                return;
            }
            let fast = b.velocity.with_y(0.0);
            let sole = Part::Inside.on(foot, -way, b.at, b.make.radius, size);
            // It gives as the ball comes in.
            let give = fast * 0.45;
            let print = self.legs.print(1 - foot);
            let stand = print.at + left_of * (0.075 * s(foot) * size) + way * (0.02 * size);
            let yaw = yaw_of(-way);
            let home = Print { at: stand.with_y(me.y) + left_of * (0.11 * s(foot) * size) - way * (0.05 * size), yaw: yaw + 0.14 * s(foot) };
            let soft = Sole { ankle: sole.ankle + give * 0.055 + Vec3::Y * 0.01, ..sole };
            let act = Act {
                foot,
                t: -after,
                plant: None,
                path: vec![
                    Knot { t: 0.0, sole, velocity: give },
                    Knot { t: 0.13, sole: soft, velocity: Vec3::ZERO },
                    Knot { t: 0.42, sole: home.sole(size), velocity: Vec3::NEG_Y * 0.2 },
                ],
                hips: vec![(0.0, stand.with_y(me.y), Vec3::ZERO), (0.42, stand.with_y(me.y), Vec3::ZERO)],
                yaw: vec![(0.0, yaw)],
                holds: vec![
                    Hold { t: -0.02, bend: Vec3::new(0.20, -0.10 * s(foot), 0.0), low: 0.055, arms: [[0.35, 0.10, 0.4]; 2], knee: 0.9 },
                    Hold { t: 0.13, bend: Vec3::new(0.22, -0.10 * s(foot), 0.0), low: 0.065, arms: [[0.42, 0.05, 0.4]; 2], knee: 0.9 },
                    Hold { t: 0.42, bend: Vec3::new(0.10, 0.0, 0.0), low: 0.03, ..Hold::default() },
                ],
            };
            self.legs.begin(act);
            let slip = 1.0 - self.skill;
            let rest = -way * (0.35 + 0.5 * slip * chance(self.seed, 7 * self.kicks).abs()) + left_of * (0.9 * slip * chance(self.seed, 7 * self.kicks + 1));
            self.coming = Some(Coming { foot, part: Part::Inside, left: after, velocity: rest, spin: Vec3::Y.cross(rest) / b.make.radius, kick: false });
            return;
        }
    }

    /// Gets behind the ball and kicks it to `to`.
    fn kick(&mut self, dt: f32, to: Vec3, hard: bool, ball: &Ball) {
        let size = self.one.build.size;
        let me = self.legs.at;
        let soon = ball.later(0.45, me.y);
        let d = (to - soon.at).with_y(0.0).normalize_or(Vec3::Z);
        let left_of = Quat::from_rotation_y(yaw_of(d)) * Vec3::X;
        let from = (me - soon.at).with_y(0.0);
        // The better foot, unless the other one is much nearer.
        let foot = if hard { self.foot } else { [usize::from(from.dot(left_of) > 0.0), self.foot][usize::from(from.dot(left_of).abs() < 0.35)] };
        if self.plan(foot, to, hard, ball) {
            return;
        }
        let s = if foot == 0 { 1.0 } else { -1.0 };
        // Comes at a slant from the side of the standing foot.
        let slant = if hard { 0.62 } else { 0.35 };
        let back = Quat::from_rotation_y(-slant * s * -1.0) * -d;
        let run = if hard { 1.25 } else { 0.80 } * size;
        let spot = soon.at.with_y(me.y) + back * run - left_of * (0.05 * s * size);
        let mut go = (spot - me).with_y(0.0);
        let behind = -from.dot(d);
        if behind < 0.30 * size && from.length() < 1.6 {
            // Round the ball, not through it.
            let side = if from.dot(left_of) >= 0.0 { 1.0 } else { -1.0 };
            go = (soon.at + left_of * (0.75 * side * size) - d * (0.55 * size) - me).with_y(0.0);
        }
        let near = go.length() < 0.30 * size;
        let wish = if near {
            // From here on straight at it.
            ((soon.at - me).with_y(0.0)).normalize_or(d) * if hard { 2.6 } else { 1.3 }
        } else {
            go.normalize_or(d) * (2.8 * go.length() + 0.5).min(self.fast) + ball.velocity.with_y(0.0) * 0.5
        };
        let face = if from.length() > 2.5 { yaw_of(go) } else { yaw_of((soon.at - me).with_y(0.0).normalize_or(d) + d * 0.8) };
        self.steer(dt, wish, face);
    }

    /// Plans the kick back from the moment it lands on the ball, if that
    /// moment can be had from here.
    fn plan(&mut self, foot: usize, to: Vec3, hard: bool, ball: &Ball) -> bool {
        let l = &self.legs;
        if !l.stands(foot) || self.coming.is_some() {
            return false;
        }
        let size = self.one.build.size;
        let s = if foot == 0 { 1.0 } else { -1.0 };
        let (me, v0) = (l.at, l.velocity);
        let other = l.sole(1 - foot).ankle;
        // A foot far behind has no time left to swing.
        let mut best: Option<(f32, f32)> = None;
        let lands = if hard { 0.115 } else { 0.13 };
        let shape = |after: f32| {
            let b = ball.later(after, me.y);
            let d = (to - b.at).with_y(0.0).normalize_or(Vec3::Z);
            let left_of = Vec3::Y.cross(d);
            let plant = b.at.with_y(me.y) - left_of * (s * if hard { 0.33 } else { 0.24 } * size) - d * (0.05 * size);
            let hips = plant + left_of * (if hard { 0.0 } else { 0.075 } * s * size) - d * (if hard { 0.13 } else { 0.07 } * size);
            (b, d, left_of, plant, hips)
        };
        for i in 0..20 {
            let after = 0.36 + 0.02 * i as f32;
            let (b, d, _, plant, hips) = shape(after);
            let mean = (hips - me).with_y(0.0) / after;
            let step = (plant - other).with_y(0.0).length() / (after - lands);
            let off = (mean - v0).length();
            if b.at.y > me.y + 0.24 || step > 6.0 || (plant - other).with_y(0.0).length() > 1.25 * size || mean.dot(d) < -0.1 {
                continue;
            }
            let cost = off + 0.4 * (after - 0.46).abs() + 0.08 * step;
            if best.is_none_or(|o| cost < o.0) {
                best = Some((cost, after));
            }
        }
        let Some((cost, after)) = best else { return false };
        if cost > if v0.length() > 1.0 { 1.35 } else { 1.7 } {
            return false;
        }
        let (b, d, left_of, plant, hips) = shape(after);
        let miss = 1.0 - self.skill;
        let n = 5 * self.kicks + 11;
        let mut spin = Vec3::ZERO;
        let mut v = if hard {
            // The inside of the laces turns it a little.
            spin = Vec3::Y * (-s * 14.0) + d.cross(Vec3::Y) * 6.0;
            drive(&b, to, 12.0 + 7.0 * self.skill, spin)
        } else {
            pass(&b, to, 2.6)
        };
        v *= 1.0 + chance(self.seed, n) * (0.02 + 0.16 * miss);
        v = Quat::from_rotation_y(chance(self.seed, n + 1) * (0.008 + if hard { 0.11 } else { 0.13 } * miss)) * v;
        if hard {
            v.y = (v.y + chance(self.seed, n + 2) * (0.25 + 4.0 * miss)).max(0.3);
        } else {
            spin = Vec3::Y.cross(v) / b.make.radius * 0.6;
        }
        let part = if hard { Part::Laces } else { Part::Inside };
        let d = v.with_y(0.0).normalize_or(d);
        let sole = part.on(foot, d, b.at, b.make.radius, size);
        // A ball leaves a fifth faster than the foot that hits it.
        let quick = v.length() / 1.2;
        let mean = ((hips - me).with_y(0.0) / after).length();
        let on = d * (0.55 * mean + if hard { 1.0 } else { 0.35 });
        let yaw = yaw_of(d);
        // Where the ankle is from the hips, as real players have it.
        let limb = LEG * size;
        let from = (-after, me, v0);
        let ride = |t: f32| if t <= 0.0 { hermite(from.1, from.2, hips, on, (t - from.0) / after, after) } else { hips + on * (t - 0.4 * t * t / WHOLE) };
        let much = if hard { 1.0 } else { (quick / 5.0).clamp(0.7, 1.5) };
        let ahead = (sole.ankle - hips).dot(d) / limb;
        let aside = (sole.ankle - hips).dot(left_of) * s / limb;
        let way: &[Way] = if hard { &SHOT } else { &PASS };
        let hit = if hard { SHOT_HIT } else { PASS_HIT };
        let mut path = vec![];
        let lift = -(after - 0.02).min(LIFT);
        if -after < lift - 0.03 {
            let now = l.sole(foot);
            path.push(Knot { t: -after, sole: now, velocity: Vec3::ZERO });
            path.push(Knot { t: lift, sole: now, velocity: v0 * 0.3 });
        }
        let knot = |w: &Way| {
            let fore = if w.t < 0.0 { ahead + (w.fore - hit.0) * much } else { w.fore * much.min(1.2) };
            let side = w.side * aside / hit.1;
            let ankle = ride(w.t).with_y(me.y + (ANKLE * size) + w.high * much.min(1.2) * limb) + d * (fore * limb) + left_of * (side * s * limb);
            let turn = Quat::from_rotation_y(yaw + w.out * s) * Quat::from_rotation_x(w.down);
            Knot { t: w.t, sole: Sole { ankle, turn, toe: 0.0 }, velocity: Vec3::ZERO }
        };
        path.extend(way.iter().filter(|w| w.t < 0.0 && w.t > lift + 0.05).map(&knot));
        path.push(Knot { t: 0.0, sole, velocity: d * quick });
        path.extend(way.iter().filter(|w| w.t > 0.0).map(&knot));
        let rest = ride(WHOLE);
        let home = Print { at: rest.with_y(me.y) + left_of * (0.10 * s * size) + d * (if hard { 0.20 } else { 0.10 } * size), yaw: yaw + 0.14 * s };
        path.push(Knot { t: WHOLE, sole: home.sole(size), velocity: Vec3::NEG_Y * 0.3 });
        // Straight on through each, without a halt anywhere.
        for i in 1..path.len() - 1 {
            let (was, next) = (path[i - 1], path[i + 1]);
            let k = &mut path[i];
            if k.t > lift && k.t != 0.0 {
                let (a, b) = ((k.sole.ankle - was.sole.ankle) / (k.t - was.t), (next.sole.ankle - k.sole.ankle) / (next.t - k.t));
                let x = (k.t - was.t) / (next.t - was.t);
                k.velocity = a * (1.0 - x) + b * x;
            }
        }
        // The other arm goes against the leg.
        let arms = |mine: [f32; 3], against: [f32; 3]| if foot == 0 { [mine, against] } else { [against, mine] };
        let k = if hard { 1.0 } else { 0.55 };
        // Bowed in the run-up, a little back at the ball; the shoulders stay behind when the leg
        // goes through.
        let holds = vec![
            Hold { t: -0.17, bend: Vec3::new(0.02 * k, -0.09 * s * k, -0.10 * s * k), low: 0.03, arms: arms([0.30 * k, 0.45 * k, 0.5], [1.05 * k, -0.55 * k, 0.25]), knee: 0.35 },
            Hold { t: 0.0, bend: Vec3::new(BACK * k, 0.04 * s * k, 0.12 * s * k), low: 0.045, arms: arms([0.45 * k, -0.15 * k, 0.4], [0.95 * k, 0.25 * k, 0.35]), knee: if hard { 0.10 } else { 0.95 } },
            Hold { t: 0.17, bend: Vec3::new(BACK * k, 0.10 * s * k, 0.50 * s * k), low: 0.03, arms: arms([0.50 * k, -0.60 * k, 0.5], [0.60 * k, 0.75 * k, 0.6]), knee: if hard { 0.0 } else { 0.7 } },
            Hold { t: WHOLE, bend: Vec3::new(0.03, 0.0, 0.05 * s * k), low: 0.03, ..Hold::default() },
        ];
        let open = if hard { [0.56, 0.40, 0.17] } else { [0.10, 0.0, -0.10] };
        let act = Act {
            foot,
            t: -after,
            plant: Some((-lands, Print { at: plant, yaw: yaw - 0.05 * s })),
            path,
            hips: vec![(0.0, hips, on), (WHOLE, rest, on * 0.2)],
            yaw: vec![(-0.17, yaw + open[0] * s), (0.0, yaw + open[1] * s), (0.13, yaw + open[2] * s), (WHOLE, yaw)],
            holds,
        };
        self.legs.begin(act);
        self.coming = Some(Coming { foot, part, left: after, velocity: v, spin, kick: true });
        true
    }
}

/// Friends with one ball: they pass, run with it, and shoot when there is a
/// goal to shoot at.
#[derive(Clone)]
pub struct Kickabout {
    pub players: Vec<Footballer>,
    pub now: Vec<Playing>,
    pub ball: Ball,
    pub goals: Vec<Goal>,
    /// Where each of them likes to be.
    pub homes: Vec<Vec3>,
    /// Whose ball it is.
    pub turn: usize,
    pub scored: u32,
    /// A fence round the field that a ball comes back from: middle and radius.
    pub fence: Option<(Vec3, f32)>,
    /// Half as wide and long as the grass is mown round the origin: in the
    /// tall grass past it a ball soon lies still.
    pub mown: Option<Vec2>,
    /// Since it is theirs, and since they have it at their feet.
    held: f32,
    clock: f32,
    seed: u32,
    n: u32,
    /// What the one who has it means to do.
    plan: Want,
    /// Which of them does as they are told, and what: somebody with keys. The
    /// steps to a ball beside them are done for them.
    pub led: Option<(usize, Want)>,
    /// How long the one who is led has left it lying.
    idle: f32,
}

impl Kickabout {
    #[must_use]
    pub fn new(players: Vec<Footballer>, ball: Ball, goals: Vec<Goal>, seed: u32) -> Self {
        let homes = players.iter().map(|p| p.place().0).collect();
        let now = vec![Playing::default(); players.len()];
        Self { players, now, ball, goals, homes, turn: 0, scored: 0, fence: None, mown: None, held: 0.0, clock: 0.0, seed, n: 0, plan: Want::Watch, led: None, idle: 0.0 }
    }

    /// One more plays, from where they stand; `home` is where they like to be.
    /// Their number.
    pub fn join(&mut self, who: Footballer, home: Vec3) -> usize {
        self.players.push(who);
        self.now.push(Playing::default());
        self.homes.push(home);
        self.players.len() - 1
    }

    /// Number `i` has had enough; the ones after them move up.
    pub fn leave(&mut self, i: usize) -> Footballer {
        let who = self.players.remove(i);
        self.now.remove(i);
        self.homes.remove(i);
        if self.turn == i {
            self.hand_over(self.nearest(self.ball.at, None));
        } else if self.turn > i {
            self.turn -= 1;
        }
        self.led = match self.led {
            Some((k, w)) if k != i => Some((k - usize::from(k > i), w)),
            _ => None,
        };
        who
    }

    fn hand_over(&mut self, to: usize) {
        (self.turn, self.held, self.plan, self.idle) = (to, 0.0, Want::Watch, 0.0);
    }

    /// Whose ball it is, when one of them is led: they take one that is nearer
    /// to them, and one that they leave lying is fetched by the others.
    fn share(&mut self, dt: f32) {
        let Some((me, want)) = self.led else { return };
        let far = |i: usize| self.players[i].place().0.distance(self.ball.at.with_y(self.players[i].place().0.y));
        let t = self.turn;
        if t != me {
            if far(me) < 1.3 && far(me) < far(t) && !self.players[t].busy() && want != Want::Watch {
                self.hand_over(me);
            }
        } else if self.players[me].busy() || far(me) < 2.5 {
            self.idle = 0.0;
        } else {
            self.idle += dt;
            let other = self.nearest(self.ball.at, Some(me));
            if self.idle > 1.5 && other != me && far(other) < 1.5 * far(me) {
                self.hand_over(other);
            }
        }
    }

    /// What somebody does who is told `want`.
    fn told(&mut self, me: usize, want: Want) -> Want {
        let p = &self.players[me];
        let (at, _, _) = p.place();
        let away = (self.ball.at - at).with_y(0.0);
        if self.turn != me {
            return if let Want::Run(v) | Want::Dribble(v) = want { Want::Run(v) } else { Want::Watch };
        }
        if p.busy() && self.plan != Want::Watch {
            return self.plan;
        }
        self.plan = Want::Watch;
        let has = p.has(&self.ball);
        match want {
            Want::Pass(_) | Want::Shoot(_) if away.length() < 2.5 => {
                self.plan = want;
                want
            }
            Want::Run(v) | Want::Dribble(v) if has => Want::Dribble(v),
            Want::Run(v) | Want::Dribble(v) if away.length() > 1.8 || v.dot(away) < 0.0 => Want::Run(v),
            Want::Watch if away.length() > 2.5 => Want::Watch,
            _ => Want::Take,
        }
    }

    fn dice(&mut self) -> f32 {
        self.n += 1;
        (chance(self.seed, self.n) * 0.7 + 0.5).clamp(0.0, 1.0)
    }

    /// What they are about to do with it: for looking on.
    #[must_use]
    pub fn plan(&self) -> Want {
        self.plan
    }

    pub fn step(&mut self, dt: f32) -> Touch {
        self.clock += dt;
        self.share(dt);
        let t = self.turn;
        let led = self.led.filter(|l| l.0 == t);
        let (at, _, _) = self.players[t].place();
        if self.players[t].has(&self.ball) {
            self.held += dt;
        } else if self.held > 0.0 && self.ball.at.distance(at) > 3.0 {
            self.held = 0.0;
        }
        if self.held > 0.0 && self.plan == Want::Watch && led.is_none() {
            self.plan = self.decide(at);
        }
        let mut all = Touch::default();
        for i in 0..self.players.len() {
            let want = match self.led {
                Some((l, want)) if l == i => self.told(i, want),
                _ if i == t => self.active(at),
                _ => self.off_the_ball(i),
            };
            // The one whose turn it is moves the ball, before the others look.
            let touch = self.players[i].step(dt, want, &mut self.ball, i == t, &self.goals, &mut self.now[i]);
            if i == t {
                all |= touch;
            }
        }
        if let Some(half) = self.mown {
            let past = Vec2::new(self.ball.at.x, self.ball.at.z).abs() - half;
            if past.max_element() > 0.0 && self.ball.at.y < 0.35 {
                self.ball.velocity *= 1.0 - 3.5 * dt;
                self.ball.spin *= 1.0 - 3.5 * dt;
            }
        }
        if let Some((middle, far)) = self.fence {
            let off = (self.ball.at - middle).with_y(0.0);
            let out = off.normalize_or(Vec3::Z);
            let v = self.ball.velocity;
            if off.length() > far && v.dot(out) > 0.0 {
                self.ball.at -= out * (off.length() - far);
                self.ball.velocity = (v - out * (1.45 * v.dot(out))) * 0.8;
            }
        }
        if self.now[t].kicked {
            let to = match self.plan {
                // To whom it was meant.
                Want::Pass(p) => self.nearest(p, Some(t)),
                _ => self.nearest(self.ball.at + self.ball.velocity * 0.5, None),
            };
            self.hand_over(to);
        }
        if all.contains(Touch::GOAL) {
            self.scored += 1;
        }
        all
    }

    fn nearest(&self, p: Vec3, but: Option<usize>) -> usize {
        (0..self.players.len()).filter(|i| Some(*i) != but).min_by(|a, b| {
            let d = |i: usize| self.players[i].place().0.distance(p);
            d(*a).total_cmp(&d(*b))
        }).unwrap_or(0)
    }

    fn decide(&mut self, at: Vec3) -> Want {
        let shot = self.dice();
        if let Some(g) = self.goals.first().copied() {
            let l = g.local(at);
            if l.z > 6.0 && l.z < 20.0 && l.x.abs() < 0.8 * l.z && shot < 0.55 {
                let side = if self.dice() < 0.5 { 1.0 } else { -1.0 };
                let (side, up) = (side * (0.55 + 0.25 * self.dice()), 0.12 + 0.6 * self.dice());
                return Want::Shoot(g.mouth(side, up));
            }
        }
        if self.players.len() < 2 {
            return Want::Dribble(Vec3::ZERO);
        }
        let mut to = (self.dice() * self.players.len() as f32) as usize % self.players.len();
        if to == self.turn {
            to = (to + 1) % self.players.len();
        }
        let (p, _, v) = self.players[to].place();
        Want::Pass(p + v * 0.6)
    }

    fn active(&mut self, at: Vec3) -> Want {
        let long = 1.2 + 1.8 * chance(self.seed, self.n + 50).abs();
        match self.plan {
            Want::Watch => Want::Take,
            // First some steps with it.
            _ if self.held < long && !self.players[self.turn].busy() => {
                let to = self.homes[self.turn] - at;
                let round = Vec3::Y.cross(to).normalize_or(Vec3::X) * 1.2;
                Want::Dribble((to * 0.8 + round).with_y(0.0).normalize_or(Vec3::Z) * 2.6)
            }
            Want::Pass(_) => {
                // Still to where they are now.
                let Want::Pass(p) = self.plan else { return Want::Take };
                let to = self.nearest(p, Some(self.turn));
                let q = self.players[to].place().0;
                if !self.players[self.turn].busy() {
                    self.plan = Want::Pass(q);
                }
                self.plan
            }
            w => w,
        }
    }

    /// Drifts about where they like to be, open to the ball.
    fn off_the_ball(&self, i: usize) -> Want {
        let (at, ..) = self.players[i].place();
        let a = self.clock * 0.23 + i as f32 * 2.1;
        let spot = self.homes[i] + Vec3::new(a.sin(), 0.0, (a * 1.3).cos()) * 1.2;
        let to = (spot - at).with_y(0.0);
        if to.length() > 0.9 { Want::Run(to.normalize() * (0.9 * to.length()).min(3.2)) } else { Want::Watch }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strides::check::Watch;
    use crate::ball::Make;

    const DT: f32 = 1.0 / 60.0;

    fn someone(at: Vec3, yaw: f32, skill: f32, seed: u32) -> Footballer {
        Footballer::new(Build::plain(1.8), at, yaw, skill, seed)
    }

    #[test]
    fn a_pass_gets_there() {
        for (far, side, seed) in [(6.0, 2.0, 1), (12.0, -4.0, 2), (18.0, 0.0, 3)] {
            let mut me = someone(Vec3::ZERO, 0.0, 1.0, seed);
            let mut ball = Ball::of(Make::SOCCER, Vec3::new(0.3, 0.11, 2.0));
            let (mut now, mut w) = (Playing::default(), Watch::default());
            let to = Vec3::new(side, 0.0, far + 2.0);
            let (mut kicked, mut near) = (None, f32::MAX);
            for i in 0..500 {
                let want = if kicked.is_some() { Want::Watch } else { Want::Pass(to) };
                me.step(DT, want, &mut ball, true, &[], &mut now);
                w.see(&me.one, &me.legs, &now.body);
                if now.kicked {
                    kicked = Some((i as f32 * DT, me.miss()));
                }
                near = near.min(ball.at.with_y(0.0).distance(to));
            }
            println!("{far}: kicked {kicked:?}, {near:.2} off; slide {:.2} hand {:.1} hips {:.1} foot off {:.3} pain {:.2} under {:.3}", w.slide, w.fast, w.jerk, w.off, w.pain, w.under);
            assert!(kicked.is_some_and(|k| k.0 < 3.0 && k.1 < 0.03) && near < 0.5);
        }
    }

    #[test]
    fn shots_go_where_they_are_aimed() {
        let goal = Goal::soccer(Vec3::ZERO, 0.0);
        let mut score = [0; 2];
        for (n, skill) in [(0, 0.95), (1, 0.2)] {
            for seed in 0..12 {
                let from = Vec3::new(seed as f32 * 1.2 - 6.0, 0.0, 13.0 + (seed % 4) as f32);
                let mut me = someone(from + Vec3::Z * 3.0, 3.1, skill, seed);
                let mut ball = Ball::of(Make::SOCCER, from.with_y(0.11));
                let mut now = Playing::default();
                let mut kicked = false;
                let mut w = Watch::default();
                let mut torn = false;
                for _ in 0..360 {
                    let before = goal.local(ball.at);
                    let want = if kicked { Want::Watch } else { Want::Shoot(goal.mouth(if seed % 2 == 0 { 0.7 } else { -0.7 }, 0.5)) };
                    if me.step(DT, want, &mut ball, true, &[goal], &mut now).contains(Touch::GOAL) {
                        score[n] += 1;
                    }
                    kicked |= now.kicked;
                    let l = goal.local(ball.at);
                    torn |= before.z >= -goal.deep - 0.6 && l.z < -goal.deep - 0.6 && l.x.abs() < 0.5 * goal.wide && l.y < goal.high;
                    w.see(&me.one, &me.legs, &now.body);
                }
                assert!(kicked, "never got to it");
                if seed < 3 {
                    println!("slide {:.2} hand {:.1} hips {:.1} foot off {:.3} pain {:.2}", w.slide, w.fast, w.jerk, w.off, w.pain);
                }
                assert!(!torn, "through the net, {}", ball.at);
            }
        }
        println!("{score:?} of 12");
        assert!(score[0] > 9 && score[1] < score[0]);
    }

    /// What seven shots and passes of two real players have in common, measured in motion capture
    /// (CMU Graphics Lab, subjects 10 and 11, free for any use). Lengths are in leg lengths, from
    /// hip to ankle; times from the hit, ms.
    #[test]
    fn a_shot_goes_like_a_real_one() {
        let goal = Goal::soccer(Vec3::ZERO, 0.0);
        for seed in 0..6 {
            let from = Vec3::new(seed as f32 * 1.6 - 4.0, 0.0, 13.0 + (seed % 3) as f32);
            let mut me = someone(from + Vec3::Z * 3.0, 3.1, 0.9, seed);
            let mut ball = Ball::of(Make::SOCCER, from.with_y(0.11));
            let (mut now, mut hit) = (Playing::default(), None);
            let mut seen: Vec<([[Vec3; 3]; 2], Vec3, Vec3, f32)> = vec![];
            let mut foot = 0;
            for i in 0..480 {
                if hit.is_some_and(|h| i > h + 26) {
                    break;
                }
                let want = if hit.is_some() { Want::Watch } else { Want::Shoot(goal.mouth(0.7, 0.5)) };
                me.step(DT, want, &mut ball, true, &[goal], &mut now);
                if now.kicked && hit.is_none() {
                    hit = Some(i);
                    foot = now.touched.unwrap();
                }
                let j = &me.one.joints;
                let g = &now.body;
                let across = g.pos[j.legs[0][0]] - g.pos[j.legs[1][0]];
                seen.push((j.legs.map(|l| l.map(|b| g.pos[b])), g.pos[0], g.pos[j.neck[0]], across.x.atan2(across.z).to_degrees()));
            }
            let h = hit.expect("never got to it");
            let leg = |i: usize, k: usize| seen[i].0[k];
            let long = { let l = leg(h, foot); l[0].distance(l[1]) + l[1].distance(l[2]) };
            let ms = |i: usize| (i as f32 - h as f32) * DT * 1000.0;
            let speed = |i: usize, k: usize| leg(i, k)[2].distance(leg(i - 1, k)[2]) / DT;
            let knee = |i: usize| { let l = leg(i, foot); (l[1] - l[0]).angle_between(l[2] - l[1]).to_degrees() };
            let most = |r: std::ops::Range<usize>, f: &dyn Fn(usize) -> f32| r.max_by(|a, b| f(*a).total_cmp(&f(*b))).unwrap();
            let floor = (0..seen.len()).flat_map(|i| [leg(i, 0)[2].y, leg(i, 1)[2].y]).fold(f32::MAX, f32::min);
            let high = |i: usize| (leg(i, foot)[2].y - floor) / long;
            let (fast, bent, before, after) = (most(h - 6..h + 6, &|i| speed(i, foot)), most(h - 30..h + 1, &knee), most(h - 30..h, &high), most(h..h + 26, &high));
            let begins = (0..h).rev().find(|i| *i < 2 || speed(*i, foot) < 0.12 * speed(fast, foot)).unwrap();
            let plants = (0..h).rev().find(|i| *i < 2 || speed(*i, 1 - foot) > 0.9).unwrap();
            let d = (leg(h, foot)[2] - leg(h - 1, foot)[2]).with_y(0.0).normalize();
            let up = seen[h].2 - seen[h].1;
            let gap = leg(h, foot)[2] - leg(h, 1 - foot)[2];
            let turns = wrap_pi((seen[h].3 - seen[h - 16].3).to_radians()).to_degrees();
            // Name, ours, and from where to where the real ones go, with a little room.
            for (what, is, from, to) in [
                ("foot, m/s", speed(fast, foot), 11.5, 16.0),
                ("foot sets off, ms", ms(begins), -360.0, -240.0),
                ("knee bent most, degrees", knee(bent), 65.0, 105.0),
                ("and when, ms", ms(bent), -110.0, -30.0),
                ("knee at the ball, degrees", knee(h), 44.0, 74.0),
                ("foot up behind", high(before), 0.43, 0.63),
                ("and when, ms", ms(before), -160.0, -90.0),
                ("foot up after", high(after), 0.12, 0.62),
                ("leans back, degrees", (-up.dot(d)).atan2(up.y).to_degrees(), 0.0, 12.0),
                ("other foot aside", d.cross(gap).y.abs() / long, 0.28, 0.50),
                ("other foot stands, ms", ms(plants), -170.0, 0.0),
                ("hips, m/s", seen[h].1.distance(seen[h - 1].1) / DT, 1.3, 2.8),
                ("hips turn, degrees", turns.abs(), 0.0, 16.0),
            ] {
                assert!(is >= from && is <= to, "shot {seed}: {what} {is:.2}, real {from} to {to}");
            }
        }
    }

    #[test]
    fn the_ball_stays_at_the_feet() {
        for speed in [1.6, 3.0, 4.5] {
            let mut me = someone(Vec3::ZERO, 0.0, 0.9, 4);
            let mut ball = Ball::of(Make::SOCCER, Vec3::new(0.0, 0.11, 0.6));
            let (mut now, mut w) = (Playing::default(), Watch::default());
            let (mut far, mut touches, mut miss) = (0.0f32, 0, 0.0f32);
            for i in 0..60 * 14 {
                // Straight, then in curves.
                let a = if i < 240 { 0.0 } else { 1.4 * ((i - 240) as f32 * DT * 0.8).sin() };
                me.step(DT, Want::Dribble(Quat::from_rotation_y(a) * Vec3::Z * speed), &mut ball, true, &[], &mut now);
                w.see(&me.one, &me.legs, &now.body);
                far = far.max(ball.at.distance(me.place().0));
                if now.touched.is_some() {
                    touches += 1;
                    miss = miss.max(me.miss());
                }
            }
            println!("{speed}: {touches} touches, ball at most {far:.2} away, off the foot {miss:.3}, went {:.1}; slide {:.2} hand {:.1} hips {:.1} pain {:.2} under {:.3}", me.place().0.length(), w.slide, w.fast, w.jerk, w.pain, w.under);
            // At a run the ball gets away a little in the sharp turns.
            assert!(touches > 12 && far < 0.5 + 0.45 * speed && miss < 0.05);
        }
    }

    #[test]
    fn friends_play() {
        let goal = Goal::small(Vec3::new(0.0, 0.0, -4.0), 0.0);
        let players = [Vec3::new(-3.0, 0.0, 4.0), Vec3::new(3.5, 0.0, 6.0), Vec3::new(0.0, 0.0, 11.0)].into_iter().enumerate().map(|(i, p)| someone(p, 0.0, 0.8, i as u32 + 1)).collect();
        let mut game = Kickabout::new(players, Ball::of(Make::SOCCER, Vec3::new(-2.0, 0.11, 5.0)), vec![goal], 3);
        game.fence = Some((Vec3::Z * 5.0, 14.0));
        let (mut turns, mut kicks, mut out) = (0, 0, 0.0f32);
        for i in 0..60 * 120 {
            let was = game.turn;
            game.step(DT);
            turns += usize::from(game.turn != was);
            kicks += usize::from(game.now.iter().any(|n| n.kicked));
            out = out.max(game.ball.at.length());
            if i % 600 == 0 {
                println!("{:.0} s: turn {} ball {:.1} plan {:?} kicks {kicks} goals {}", i as f32 * DT, game.turn, game.ball.at, game.plan(), game.scored);
            }
        }
        println!("{turns} turns, {kicks} kicks, {} goals, ball at most {out:.0} m off", game.scored);
        assert!(kicks > 11 && turns > 8 && game.scored > 1);
    }

    /// Somebody who runs after the ball and wants to shoot nearly all the time gets to.
    #[test]
    fn who_wants_to_kick_kicks() {
        let goals = [1.0, -1.0].map(|s| Goal::small(Vec3::Z * 9.0 * s, if s > 0.0 { std::f32::consts::PI } else { 0.0 }));
        let friends = [Vec3::new(-3.0, 0.0, 2.0), Vec3::new(3.0, 0.0, 4.0), Vec3::new(0.0, 0.0, -4.0)].into_iter().enumerate().map(|(i, p)| someone(p, 0.0, 0.8, i as u32 + 1)).collect();
        let mut game = Kickabout::new(friends, Ball::of(Make::SOCCER, Vec3::new(0.0, 0.11, 1.0)), goals.to_vec(), 3);
        game.fence = Some((Vec3::ZERO, 11.0));
        let me = game.join(someone(Vec3::new(0.0, 0.0, 6.0), 3.1, 0.8, 7), Vec3::new(0.0, 0.0, 6.0));
        let (mut kicks, mut asked, mut mine) = (0, 0, 0);
        for i in 0..60 * 60 {
            let (at, yaw, _) = game.players[me].place();
            let ball = (game.ball.at - at).with_y(0.0);
            let run = Want::Run(if ball.length() > 0.9 { ball.normalize() * 3.2 } else { Vec3::ZERO });
            mine += usize::from(game.turn == me);
            let ahead = Quat::from_rotation_y(yaw) * Vec3::Z;
            let want = if i % 120 >= 102 || (game.turn != me && ball.length() > 0.9) {
                run
            } else if let Some(g) = goals.iter().find(|g| g.local(at).z > 1.5 && (g.at - at).with_y(0.0).normalize().dot(ahead) > 0.8) {
                Want::Shoot(g.mouth(0.3, 0.34))
            } else {
                Want::Pass(game.players[0].place().0)
            };
            asked += usize::from(game.turn == me && matches!(want, Want::Pass(_) | Want::Shoot(_)));
            game.led = Some((me, want));
            game.step(DT);
            kicks += usize::from(game.now[me].kicked);
        }
        println!("{kicks} kicks, had it {mine}, asked {asked}, goals {}", game.scored);
        assert!(kicks > 5);
    }

    /// Somebody with keys joins two friends: they run to the ball, take it
    /// along, pass and score; what they leave lying the others fetch; and when
    /// they have had enough the game goes on.
    #[test]
    fn somebody_joins_in() {
        let goal = Goal::small(Vec3::new(0.0, 0.0, -9.0), 0.0);
        let friends = [Vec3::new(-3.0, 0.0, 2.0), Vec3::new(3.0, 0.0, 4.0)].into_iter().enumerate().map(|(i, p)| someone(p, 0.0, 0.8, i as u32 + 1)).collect();
        let mut game = Kickabout::new(friends, Ball::of(Make::SOCCER, Vec3::new(0.0, 0.11, 1.0)), vec![goal], 3);
        game.fence = Some((Vec3::ZERO, 12.0));
        let me = game.join(someone(Vec3::new(0.0, 0.0, 9.0), 3.1, 0.9, 7), Vec3::new(0.0, 0.0, 7.0));
        let (mut mine, mut passes, mut shots) = (0, 0, 0);
        for i in 0..60 * 150 {
            let at = game.players[me].place().0;
            let ball = (game.ball.at - at).with_y(0.0);
            let has = game.turn == me && game.players[me].has(&game.ball);
            mine += usize::from(has);
            let want = match i % 1200 {
                // Stands and does nothing for a while.
                900.. => Want::Watch,
                _ if !has => Want::Run(ball.clamp_length_max(1.0) * 4.0),
                k if k % 200 < 100 => Want::Run((goal.at - at).normalize() * 3.0),
                k if k < 500 => Want::Pass(game.players[0].place().0),
                _ => Want::Shoot(goal.mouth(0.4, 0.3)),
            };
            game.led = Some((me, want));
            game.step(DT);
            assert!(game.players[me].place().0.distance(at) < 0.15, "jumps at {i}");
            if game.now[me].kicked {
                match want {
                    Want::Pass(_) => passes += 1,
                    _ => shots += 1,
                }
            }
        }
        println!("had it {:.0} s, {passes} passes, {shots} shots, {} goals", mine as f32 * DT, game.scored);
        assert!(mine > 600 && passes > 1 && shots > 1 && game.scored > 0);
        // Somebody who stands far off with it: the others come for it.
        game.led = Some((me, Want::Watch));
        game.leave(me);
        assert!(game.led.is_none() && game.turn < 2);
        let mut kicks = 0;
        for _ in 0..60 * 30 {
            game.step(DT);
            kicks += usize::from(game.now.iter().any(|n| n.kicked));
        }
        assert!(kicks > 2, "{kicks}");
    }

    #[test]
    fn move_to_teleport_resets_give_without_spike() {
        let angle_deg = |a: Quat, b: Quat| {
            let q = (a.conjugate() * b).normalize();
            (2.0 * Vec3::new(q.x, q.y, q.z).length().atan2(q.w.abs())).to_degrees()
        };
        let chest_head = |p: &Footballer| (p.one.joints.trunk[3], p.one.joints.neck[2]);

        // Build real momentum and prime Give before teleporting.
        let mut primed = someone(Vec3::ZERO, 0.0, 0.9, 13);
        let (chest, head) = chest_head(&primed);
        let mut ball = Ball::of(Make::SOCCER, Vec3::new(0.0, 0.11, 20.0));
        let mut out = Playing::default();
        for _ in 0..30 {
            primed.step(DT, Want::Run(Vec3::Z * 4.5), &mut ball, true, &[], &mut out);
        }

        // Large teleport via move_to matches a fresh Give baseline with zero spike.
        let mut big = primed.clone();
        let mut big_ref = primed.clone();
        big.move_to(Vec3::new(15.0, 0.0, 0.0));
        big_ref.legs.at = Vec3::new(15.0, 0.0, 0.0);
        big_ref.legs.reset_give();
        let mut ball_a = Ball::of(Make::SOCCER, Vec3::new(15.0, 0.11, 20.0));
        let mut ball_b = ball_a;
        let (mut out_a, mut out_b) = (Playing::default(), Playing::default());
        big.step(DT, Want::Watch, &mut ball_a, true, &[], &mut out_a);
        big_ref.step(DT, Want::Watch, &mut ball_b, true, &[], &mut out_b);
        assert!(out_a.body.pos.iter().all(|v| v.is_finite()));
        assert!(out_a.body.rot.iter().all(|q| q.is_finite()));
        assert!(angle_deg(out_a.body.rot[chest], out_b.body.rot[chest]) < 1e-4);
        assert!(angle_deg(out_a.body.rot[head], out_b.body.rot[head]) < 1e-4);

        // Small move_to (< 1 m threshold) also clears Give so there is no impulse spike.
        let target = primed.place().0 + Vec3::new(0.5, 0.0, 0.0);
        let mut moved = primed.clone();
        let mut steady = primed.clone();
        let mut unreset = primed;
        moved.move_to(target);
        steady.legs.at = target;
        steady.legs.reset_give();
        unreset.legs.at = target;
        let (mut bm, mut bs, mut bu) = (ball, ball, ball);
        let (mut om, mut os, mut ou) = (Playing::default(), Playing::default(), Playing::default());
        moved.step(DT, Want::Watch, &mut bm, true, &[], &mut om);
        steady.step(DT, Want::Watch, &mut bs, true, &[], &mut os);
        unreset.step(DT, Want::Watch, &mut bu, true, &[], &mut ou);
        assert!(angle_deg(om.body.rot[chest], os.body.rot[chest]) < 1e-4);
        assert!(angle_deg(om.body.rot[head], os.body.rot[head]) < 1e-4);
        assert!(
            angle_deg(ou.body.rot[chest], os.body.rot[chest]) > 0.05
                || angle_deg(ou.body.rot[head], os.body.rot[head]) > 0.05,
            "expected unreset 0.5 m jump to show Give spike"
        );

        // dt > 0.25 and NaN safety after move_to.
        big.step(0.5, Want::Watch, &mut ball_a, true, &[], &mut out_a);
        assert!(out_a.body.pos.iter().all(|v| v.is_finite()));
        assert!(out_a.body.rot.iter().all(|q| q.is_finite()));
        big.legs.pose(f32::NAN, &big.one, &mut out_a.body);
        assert!(out_a.body.pos.iter().all(|v| v.is_finite()));
        assert!(out_a.body.rot.iter().all(|q| q.is_finite()));
    }
}
