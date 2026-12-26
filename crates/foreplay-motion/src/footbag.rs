// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Hacky sack: a small bag is kept off the ground with everything but the
//! hands.
//!
//! The bag flies by itself ([`crate::ball::Make::FOOTBAG`]). Whoever it comes
//! to looks where it will come down and which way of kicking it is nearest:
//! the inside or the outside of either foot, the toes, a knee. They step
//! under it, the leg goes up to meet it, and the bag leaves as fast as that
//! leg sends it. Now and then it is caught on the toes and stands there for a
//! moment. What falls is picked up and thrown to somebody else.
//!
//! ```
//! use bevy_math::Vec3;
//! use foreplay_motion::duo::Build;
//! use foreplay_motion::footbag::Circle;
//! let mut circle = Circle::new((0..3).map(|i| (Build::plain(1.7 + 0.05 * i as f32), 0.9)).collect(), Vec3::ZERO, 7);
//! let mut most = 0;
//! for _ in 0..60 * 30 {
//!     circle.step(1.0 / 60.0);
//!     most = most.max(circle.rally);
//! }
//! assert!(most > 3);
//! ```

use crate::ball::{Ball, GRAVITY, Make, Touch};
use crate::duo::{Build, Fingers};
use crate::limbs::{One, Sign, basis, ease};
use crate::skeleton::wrap_pi;
use crate::soccer::{Playing, chance};
use crate::strides::{ANKLE, Act, Hold, Knot, Legs, Print, Sole};
use bevy_math::{Quat, Vec3};

/// What a bag is kicked with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kick {
    Inside,
    Outside,
    Toes,
    Knee,
}

impl Kick {
    pub const ALL: [Self; 4] = [Self::Inside, Self::Outside, Self::Toes, Self::Knee];

    /// Where the bag is met, for somebody of 1.75 m: out to the side of the
    /// leg, up, ahead of the hips.
    fn place(self) -> Vec3 {
        match self {
            Self::Inside => Vec3::new(0.02, 0.50, 0.27),
            Self::Outside => Vec3::new(0.40, 0.46, 0.02),
            Self::Toes => Vec3::new(0.12, 0.30, 0.55),
            Self::Knee => Vec3::new(0.12, 0.98, 0.34),
        }
    }

    /// How little they like it.
    fn cost(self) -> f32 {
        match self {
            Self::Inside => 0.0,
            Self::Toes => 0.08,
            Self::Knee => 0.12,
            Self::Outside => 0.16,
        }
    }

    /// How much the knee points out.
    fn knee(self) -> f32 {
        match self {
            Self::Inside => 1.05,
            Self::Outside => -0.35,
            _ => 0.10,
        }
    }

    /// Where on the foot, from its ankle, and the way it faces there.
    fn spot(self, s: f32) -> (Vec3, Vec3) {
        match self {
            Self::Inside => (Vec3::new(-0.042 * s, -0.030, 0.050), Vec3::X * -s),
            Self::Outside => (Vec3::new(0.045 * s, -0.035, 0.060), Vec3::X * s),
            _ => (Vec3::new(0.0, -0.028, 0.125), Vec3::new(0.0, 0.93, 0.37)),
        }
    }

    /// The foot that has the bag on it at `bag`, facing `up`, for somebody
    /// whose heading is `yaw`.
    fn on(self, foot: usize, bag: Vec3, up: Vec3, radius: f32, yaw: f32, size: f32) -> Sole {
        let s = if foot == 0 { 1.0 } else { -1.0 };
        if self == Self::Knee {
            // The shin hangs from the knee the bag is on.
            let ahead = Quat::from_rotation_y(yaw) * Vec3::Z;
            let knee = bag - up * (radius + 0.075 * size) + ahead * (0.09 * size);
            let ankle = knee - Vec3::Y * (0.395 * size) - ahead * (0.09 * size);
            return Sole { ankle, turn: Quat::from_rotation_y(yaw) * Quat::from_rotation_x(0.55), toe: 0.0 };
        }
        let (at, n) = self.spot(s);
        let toes = match self {
            Self::Inside => Quat::from_rotation_y(yaw + 0.25 * s) * Vec3::Z,
            Self::Outside => Quat::from_rotation_y(yaw + 0.55 * s) * Vec3::Z,
            _ => Quat::from_rotation_y(yaw) * Vec3::Z,
        };
        let square = |a: Vec3, b: Vec3| b.reject_from_normalized(a).normalize_or(a.any_orthonormal_vector());
        let turn = basis(n, square(n, Vec3::Z), up, square(up, toes));
        Sole { ankle: bag - up * radius - turn * at * size, turn, toe: 0.0 }
    }

    /// The middle of a bag that lies on such a foot.
    fn carries(self, foot: usize, sole: Sole, radius: f32, size: f32) -> Vec3 {
        let s = if foot == 0 { 1.0 } else { -1.0 };
        let (at, n) = self.spot(s);
        sole.ankle + sole.turn * (at * size + n * radius)
    }
}

/// From the middle of the palm to where finger tips hold something small.
const TIPS: f32 = 0.085;

/// What somebody means to do.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Want {
    #[default]
    Watch,
    /// Keeps it up, for themselves.
    Keep,
    /// Kicks it to somebody who stands here.
    To(Vec3),
    /// Catches it on the toes, and then on to somebody here.
    Stall(Vec3),
    /// Picks it up and throws it to somebody here.
    Serve(Vec3),
}

#[derive(Clone, Copy, Debug)]
struct Coming {
    kick: Kick,
    foot: usize,
    /// Until it is met; when it leaves again counts from there.
    left: f32,
    leaves: f32,
    velocity: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Hand {
    Empty,
    /// Goes down for it.
    Down,
    /// Holds it, since so long, and how it threw.
    Has(f32),
    /// Threw it so long ago.
    Threw(f32),
}

/// Somebody who plays.
#[derive(Clone)]
pub struct Hacker {
    one: One,
    legs: Legs,
    /// From 0 (it falls most of the time) to 1.
    pub skill: f32,
    seed: u32,
    n: u32,
    coming: Option<Coming>,
    on_foot: bool,
    hand: Hand,
    /// How much the hand is with the bag, and where it was.
    with: f32,
    reach: Vec3,
    /// How much further down they go, whose arm is too short for the ground.
    deeper: f32,
    /// The way the palm faces, and the fingers.
    palm: [Vec3; 2],
    /// How far out in the fingers the bag is.
    out: f32,
    /// What they last kicked it with.
    pub last: Option<Kick>,
}

/// How something thrown from `from` comes to `to`, falling, after going up to
/// `top`.
#[must_use]
pub fn lob(make: Make, from: Vec3, to: Vec3, top: f32) -> Vec3 {
    let top = top.max(from.y + 0.05).max(to.y + 0.05);
    let mut aim = to;
    let mut v = Vec3::ZERO;
    let mut high = top;
    for _ in 0..4 {
        let up = (2.0 * GRAVITY * (high - from.y)).sqrt();
        let takes = up / GRAVITY + (2.0 * (high - to.y) / GRAVITY).sqrt();
        v = (aim - from).with_y(0.0) / takes + Vec3::Y * up;
        let mut b = Ball { velocity: v, ..Ball::of(make, from) };
        let mut reached = from.y;
        for _ in 0..500 {
            b.step(1.0 / 240.0, f32::MIN, None);
            reached = reached.max(b.at.y);
            if b.velocity.y < 0.0 && b.at.y <= to.y {
                break;
            }
        }
        aim += (to - b.at).with_y(0.0);
        high += top - reached;
    }
    v
}

impl Hacker {
    #[must_use]
    pub fn new(build: Build, at: Vec3, yaw: f32, skill: f32, seed: u32) -> Self {
        let mut one = One::new(build);
        one.calm = true;
        let legs = Legs::new(at, yaw, one.build.size);
        let reach = Quat::from_rotation_y(yaw) * Vec3::new(-0.2, 0.9, 0.25);
        Self { one, legs, skill, seed, n: 0, coming: None, on_foot: false, hand: Hand::Empty, with: 0.0, reach, deeper: 0.0, palm: [Vec3::Y, Vec3::Z], out: 0.0, last: None }
    }

    #[must_use]
    pub fn place(&self) -> (Vec3, f32, Vec3) {
        (self.legs.at, self.legs.yaw, self.legs.velocity)
    }

    /// The bag is in the hand.
    pub fn give(&mut self) {
        self.hand = Hand::Has(0.0);
        self.with = 1.0;
    }

    #[must_use]
    pub fn holds(&self) -> bool {
        matches!(self.hand, Hand::Has(_)) || self.on_foot
    }

    /// A leg is up for it, or an arm.
    #[must_use]
    pub fn busy(&self) -> bool {
        self.coming.is_some() || self.legs.acts().is_some() || self.hand != Hand::Empty
    }

    fn dice(&mut self) -> f32 {
        self.n += 1;
        chance(self.seed, self.n)
    }

    /// `dt` seconds later; only one of the circle has the bag as `ours` and
    /// moves it. `home` is where they like to stand and `middle` where they
    /// look when nothing is up.
    #[allow(clippy::too_many_arguments)]
    pub fn step(&mut self, dt: f32, want: Want, bag: &mut Ball, ours: bool, home: Vec3, middle: Vec3, out: &mut Playing) -> Touch {
        (out.touched, out.kicked) = (None, false);
        let size = self.one.build.size;
        let floor = self.legs.at.y;
        self.legs.gaze = if ours || bag.at.y > floor + 0.2 { bag.at } else { bag.at.lerp(middle + Vec3::Y * 1.5, 0.4) };
        let serves = matches!(want, Want::Serve(_)) && ours || self.hand != Hand::Empty;
        self.legs.rest = Hold { arms: [[0.05, 0.05, 0.25]; 2], ..Hold::default() };
        if self.legs.acts().is_none() {
            if serves {
                self.fetch(dt, bag);
            } else if ours && want != Want::Watch {
                self.under(dt, want, bag);
            } else {
                self.home(dt, home, bag.at);
            }
        }
        self.legs.step(dt);
        let mut touch = Touch::default();
        let radius = bag.make.radius;
        if ours && !matches!(self.hand, Hand::Has(_)) {
            if let Some(c) = &mut self.coming {
                c.left -= dt;
                let c = *c;
                if c.left > 0.0 {
                    touch = bag.step(dt, floor, None);
                } else {
                    if !self.on_foot && c.left > -dt - 1e-4 {
                        bag.step((dt + c.left).max(0.0), floor, None);
                        let back = self.legs.foot_speed(c.foot) * -c.left;
                        let sole = self.legs.sole(c.foot);
                        let there = if c.kick == Kick::Knee { bag.at } else { c.kick.carries(c.foot, Sole { ankle: sole.ankle - back, ..sole }, radius, size) };
                        if there.distance(bag.at) < 0.07 {
                            self.on_foot = true;
                            out.touched = Some(c.foot);
                            self.last = Some(c.kick);
                        } else {
                            self.coming = None;
                        }
                    }
                    if self.on_foot && -c.left >= c.leaves {
                        // Off it goes, from where the foot has it.
                        self.on_foot = false;
                        self.coming = None;
                        bag.velocity = c.velocity;
                        bag.spin = Vec3::new(self.dice(), self.dice(), self.dice()) * 6.0;
                        bag.step((-c.left - c.leaves).min(dt), floor, None);
                        out.kicked = true;
                    } else if self.on_foot {
                        let sole = self.legs.sole(c.foot);
                        let to = c.kick.carries(c.foot, sole, radius, size);
                        bag.velocity = (to - bag.at) / dt.max(1e-4);
                        bag.at = to;
                    }
                }
            } else {
                touch = bag.step(dt, floor, None);
            }
        }
        self.legs.pose(dt, &self.one, &mut out.body);
        self.hands(dt, want, bag, ours, out);
        touch
    }

    fn steer(&mut self, dt: f32, wish: Vec3, face: f32, fast: f32) {
        let l = &mut self.legs;
        let change = wish.with_y(0.0).clamp_length_max(fast) - l.velocity;
        l.velocity += (change * (11.0 * dt).min(1.0)).clamp_length_max(8.0 * dt);
        let turn = wrap_pi(face - l.yaw);
        l.yaw = wrap_pi(l.yaw + (turn * (7.0 * dt).min(1.0)).clamp(-5.0 * dt, 5.0 * dt));
    }

    fn sink(&mut self, dt: f32, low: f32) {
        self.legs.low += (low - self.legs.low) * (7.0 * dt).min(1.0);
    }

    fn home(&mut self, dt: f32, home: Vec3, bag: Vec3) {
        let to = (home - self.legs.at).with_y(0.0);
        let look = (bag - self.legs.at).with_y(0.0);
        let face = if look.length() > 0.4 { look.x.atan2(look.z) } else { self.legs.yaw };
        // They do not mind small ways.
        let go = if to.length() > 0.25 || self.legs.velocity.length() > 0.3 && to.length() > 0.08 { to * 1.6 } else { Vec3::ZERO };
        self.steer(dt, go, face, 1.2);
        self.sink(dt, 0.015);
    }

    /// Under the bag, and up with a leg when it is time.
    fn under(&mut self, dt: f32, want: Want, bag: &Ball) {
        let size = self.one.build.size;
        let (me, yaw) = (self.legs.at, self.legs.yaw);
        self.sink(dt, 0.035);
        self.legs.rest.arms = [[0.22, 0.18, 0.75], [0.22, 0.12, 0.65]];
        // They turn to where it comes from, while there is time.
        let from = -bag.velocity.with_y(0.0);
        let face = if from.length() > 0.8 { from.x.atan2(from.z) } else { yaw };
        let turn = Quat::from_rotation_y(yaw);
        let mut best: Option<(f32, Kick, usize, f32, Ball, Vec3)> = None;
        // Where it falls through each height.
        let heights = Kick::ALL.map(|k| me.y + k.place().y * size);
        let mut b = *bag;
        let mut t = 0.0;
        while b.at.y > me.y + 0.2 && t < 1.8 {
            let was = b;
            b.step(1.0 / 120.0, me.y, None);
            t += 1.0 / 120.0;
            for (k, h) in Kick::ALL.into_iter().zip(heights) {
                if !(was.at.y >= h && b.at.y < h) || t < 0.20 {
                    continue;
                }
                if matches!(want, Want::Stall(_)) && k != Kick::Toes {
                    continue;
                }
                for foot in 0..2 {
                    let s = if foot == 0 { 1.0 } else { -1.0 };
                    let p = k.place() * Vec3::new(s, 0.0, 1.0) * size;
                    let hips = b.at.with_y(me.y) - turn * p;
                    let go = hips - me - self.legs.velocity * 0.15;
                    // What is far has to be run for.
                    let late = go.length() / (t - 0.12_f32).max(0.05);
                    let cost = go.length() + k.cost() + 0.25 * (late - 1.6).max(0.0);
                    if best.as_ref().is_none_or(|o| cost < o.0) {
                        best = Some((cost, k, foot, t, b, hips));
                    }
                }
            }
        }
        let Some((_, kick, foot, after, there, hips)) = best else {
            // Too late for it: they still go for it.
            let to = (bag.at - me).with_y(0.0);
            self.steer(dt, to * 2.0, face, 1.5);
            return;
        };
        let go = (hips - me).with_y(0.0);
        // Just in time, with small quick steps.
        self.steer(dt, go / (after - 0.22).max(0.16), face, 2.8);
        if after > 0.46 || !self.legs.stands(foot) || after > 0.36 && !self.legs.stands(1 - foot) {
            return;
        }
        self.meet(want, kick, foot, after, there, hips);
    }

    /// The leg goes up to meet the bag `after` seconds from now, where it is
    /// as `there`.
    fn meet(&mut self, want: Want, kick: Kick, foot: usize, after: f32, there: Ball, hips: Vec3) {
        let size = self.one.build.size;
        let s = if foot == 0 { 1.0 } else { -1.0 };
        let (me, yaw) = (self.legs.at, self.legs.yaw);
        let turn = Quat::from_rotation_y(yaw);
        let radius = there.make.radius;
        let miss = 1.0 - self.skill;
        // As far as they get in that time.
        let drift = self.legs.velocity * (0.5 * after);
        let hips = me + drift + (hips - me - drift).with_y(0.0).clamp_length_max(0.65 * after);
        // Out of reach they stretch for it all the same.
        let hip = hips.with_y(me.y + 0.86 * size) + turn * Vec3::X * (0.09 * s * size);
        let reaches = |foot: Vec3| hip + (foot - hip).clamp_length_max(0.82 * size);
        let first = kick.on(foot, there.at, Vec3::Y, radius, yaw, size).ankle;
        let gets = reaches(first).distance(first) < 0.05;
        let stall = if let (Want::Stall(_), true) = (want, gets) { 0.55 + 0.3 * self.dice().abs() } else { 0.0 };
        // How high it goes next.
        let own = me.y + (1.35 + 0.18 * self.dice()) * size;
        // A bag that stood goes up from a little higher.
        let from = there.at + Vec3::Y * if stall > 0.0 { 0.10 } else { 0.0 };
        let mut v = match want {
            Want::To(p) | Want::Stall(p) => {
                // Nobody is sent it who ran off too far.
                let p = me + (p - me).with_y(0.0).clamp_length_max(2.6);
                let way = (me - p).normalize_or(Vec3::Z);
                lob(there.make, from, p + way * (0.24 * size) + Vec3::Y * (0.50 * size), me.y + (1.75 + 0.15 * self.dice()) * size)
            }
            _ => lob(there.make, from, hips + turn * Vec3::new(0.0, 0.50, 0.28) * size, own),
        };
        let wild = Vec3::new(self.dice(), 0.4 * self.dice(), self.dice());
        v += wild * (0.08 + 1.5 * miss);
        // It is met square to the change it gets.
        let up = (v - there.velocity).normalize_or(Vec3::Y);
        let up = (up + Vec3::Y * 0.6).normalize();
        let sole = kick.on(foot, there.at, up, radius, yaw, size);
        let sole = Sole { ankle: reaches(sole.ankle), ..sole };
        // A bag hardly bounces: it leaves about as fast as the foot goes.
        let through = Vec3::Y * ((v.y - 0.18 * there.velocity.y.abs()) / 1.18).max(0.6) + v.with_y(0.0) * 0.5;
        let print = self.legs.print(1 - foot);
        // The other foot stands, or makes one more step to be under it.
        let spot = hips - turn * Vec3::X * (0.075 * s * size);
        let off = (print.at - spot).with_y(0.0);
        let step = off.length() > 0.10 * size || !self.legs.stands(1 - foot);
        let stand = if step { spot + off.clamp_length_max(0.04 * size) } else { print.at };
        let stand = stand.with_y(me.y);
        // Over the foot that stands.
        let over = stand + turn * Vec3::X * (0.035 * s * size);
        let home = Print { at: over + turn * Vec3::new(0.10 * s * size, 0.0, 0.03 * size), yaw: yaw + 0.14 * s };
        let below = Sole { ankle: (sole.ankle - Vec3::Y * (0.24 * size)).lerp(home.at.with_y(sole.ankle.y - 0.24 * size), 0.25), ..sole };
        let below = Sole { ankle: below.ankle.with_y(below.ankle.y.max(me.y + (ANKLE + 0.03) * size)), turn: Quat::from_rotation_y(yaw + 0.2 * s).slerp(sole.turn, 0.7), toe: 0.0 };
        let mut path = vec![];
        if after > 0.33 {
            // Not up before it is time.
            path.push(Knot { t: -after, sole: self.legs.sole(foot), velocity: Vec3::ZERO });
            path.push(Knot { t: -0.32, sole: self.legs.sole(foot), velocity: Vec3::ZERO });
        }
        let lift = |sole: Sole, by: f32| Sole { ankle: sole.ankle + Vec3::Y * (by * size), ..sole };
        let mut end = 0.0;
        if stall > 0.0 {
            // Down with it until it lies still, then a toss.
            let fall = there.velocity * 0.55;
            let soft = Sole { ankle: sole.ankle + fall * 0.045, ..sole };
            path.push(Knot { t: -0.12, sole: Sole { ankle: sole.ankle - fall * 0.05 - Vec3::Y * 0.02, ..sole }, velocity: Vec3::ZERO });
            path.push(Knot { t: 0.0, sole, velocity: fall });
            path.push(Knot { t: 0.11, sole: soft, velocity: Vec3::ZERO });
            path.push(Knot { t: stall - 0.24, sole: lift(soft, 0.015), velocity: Vec3::ZERO });
            path.push(Knot { t: stall - 0.10, sole: lift(soft, -0.05), velocity: Vec3::ZERO });
            end = stall;
            let toss = Sole { ankle: sole.ankle + from - there.at, ..sole };
            path.push(Knot { t: stall, sole: toss, velocity: v.clamp_length_max(4.0) * 0.95 });
            path.push(Knot { t: stall + 0.08, sole: lift(toss, 0.08), velocity: Vec3::ZERO });
        } else {
            path.push(Knot { t: -0.13, sole: below, velocity: Vec3::Y * 0.8 });
            path.push(Knot { t: 0.0, sole, velocity: through });
            path.push(Knot { t: 0.09, sole: lift(sole, 0.07), velocity: Vec3::ZERO });
        }
        path.push(Knot { t: end + 0.40, sole: home.sole(size), velocity: Vec3::NEG_Y * 0.2 });
        // Arms out for balance, the trunk over the standing leg.
        let k = if kick == Kick::Knee { 0.8 } else { 1.0 };
        let (mine, other) = match kick {
            Kick::Inside => ([0.62, 0.15, 0.7], [0.70, 0.05, 0.6]),
            Kick::Outside => ([0.35, 0.35, 0.8], [0.95, 0.05, 0.4]),
            Kick::Toes => ([0.45, -0.10, 0.5], [0.55, 0.35, 0.6]),
            Kick::Knee => ([0.40, -0.15, 0.7], [0.50, 0.30, 0.8]),
        };
        let arms = if foot == 0 { [mine, other] } else { [other, mine] };
        let bow = match kick {
            Kick::Inside => Vec3::new(0.22, -0.10 * s, 0.10 * s),
            Kick::Outside => Vec3::new(0.10, -0.24 * s, 0.28 * s),
            Kick::Toes => Vec3::new(0.14, -0.05 * s, 0.0),
            Kick::Knee => Vec3::new(-0.02, -0.05 * s, 0.0),
        };
        let up_there = Hold { t: 0.0, bend: bow * k, low: 0.05, arms, knee: kick.knee() };
        let holds = vec![Hold { t: -0.12, low: 0.055, ..up_there }, up_there, Hold { t: end + 0.08, ..up_there }, Hold { t: end + 0.40, low: 0.03, ..Hold::default() }];
        let act = Act {
            foot,
            t: -after,
            plant: step.then_some((-0.10, Print { at: stand, yaw: yaw - 0.10 * s })),
            path,
            hips: vec![(-0.05, over, Vec3::ZERO), (end + 0.18, over, Vec3::ZERO), (end + 0.40, over + turn * Vec3::X * (0.05 * s * size), Vec3::ZERO)],
            yaw: vec![(0.0, yaw)],
            holds,
        };
        self.legs.begin(act);
        self.coming = Some(Coming { kick, foot, left: after, leaves: stall, velocity: v });
    }

    /// Goes to a bag on the ground.
    fn fetch(&mut self, dt: f32, bag: &Ball) {
        let size = self.one.build.size;
        let me = self.legs.at;
        let to = (bag.at - me).with_y(0.0);
        match self.hand {
            Hand::Empty => {
                // Beside it rather than on it.
                let stop = Quat::from_rotation_y(self.legs.yaw) * Vec3::new(-0.14, 0.0, 0.36) * size;
                let go = to - stop;
                let face = if to.length() > 0.5 { to.x.atan2(to.z) } else { self.legs.yaw };
                self.steer(dt, go * 3.0, face, 1.7);
                self.sink(dt, 0.02);
                self.deeper = 0.0;
                if go.length() < 0.10 && self.legs.velocity.length() < 0.25 && bag.velocity.length() < 0.2 {
                    self.hand = Hand::Down;
                }
            }
            Hand::Down => {
                self.steer(dt, Vec3::ZERO, self.legs.yaw, 1.0);
                self.legs.rest = Hold { bend: Vec3::new(0.22 + 1.2 * self.deeper, -0.16, 0.12), arms: [[0.15, 0.10, 0.45], [0.0; 3]], ..Hold::default() };
                self.legs.low += ((0.45 + self.deeper - self.legs.low) * (5.0 * dt)).min(0.9 * dt);
            }
            Hand::Has(_) | Hand::Threw(_) => {
                self.steer(dt, Vec3::ZERO, self.legs.yaw, 1.0);
                self.legs.low += (0.02 - self.legs.low) * (5.0 * dt).min(1.0);
            }
        }
    }

    /// The right hand, when it has to do with the bag.
    fn hands(&mut self, dt: f32, want: Want, bag: &mut Ball, ours: bool, out: &mut Playing) {
        let size = self.one.build.size;
        let (me, yaw) = (self.legs.at, self.legs.yaw);
        let turn = Quat::from_rotation_y(yaw);
        let radius = bag.make.radius;
        let v = |x: f32, y: f32, z: f32| turn * Vec3::new(x, y, z);
        out.fingers = [Fingers { curl: 0.30, ..Fingers::default() }; 2];
        // The palm's place, the way it faces, and how much it is there.
        let waist = me + v(-0.17, 1.02, 0.34) * size;
        let (mut to, mut faces, mut fingers, mut on) = (self.reach + me, v(0.2, 1.0, 0.1), v(0.1, 0.0, 1.0), 0.0);
        match self.hand {
            Hand::Empty => {}
            Hand::Down => {
                on = 1.0;
                // With the finger tips, from above and a little from the side.
                (faces, fingers) = (v(0.75, -0.25, -0.35).normalize(), v(0.15, -1.0, 0.30).normalize());
                to = bag.at - fingers * TIPS - faces * radius;
            }
            Hand::Has(t) => {
                on = 1.0;
                let t = t + dt;
                self.out = 1.0 - ease(t / 0.6);
                self.hand = Hand::Has(t);
                to = waist;
                if let (Want::Serve(p), true) = (want, ours) {
                    // Turns to them, down and up again, and lets go.
                    let way = (p - me).with_y(0.0);
                    let face = way.x.atan2(way.z);
                    let off = wrap_pi(face - self.legs.yaw);
                    if t < 0.75 {
                        self.legs.yaw = wrap_pi(self.legs.yaw + (off * 6.0).clamp(-3.0, 3.0) * dt);
                    }
                    self.legs.gaze = if t > 0.7 { p + Vec3::Y * 1.2 } else { bag.at };
                    let low = me + v(-0.21, 0.80, 0.05) * size;
                    let high = me + v(-0.15, 1.12, 0.50) * size;
                    let (a, b) = (ease((t - 0.80) / 0.28), ((t - 1.08) / 0.17).clamp(0.0, 1.0));
                    to = waist.lerp(low, a).lerp(high, b * b);
                    if t >= 1.25 {
                        let aim = p - way.normalize_or(Vec3::Z) * (0.24 * size) + Vec3::Y * (0.50 * size);
                        bag.at = high + Vec3::Y * radius;
                        bag.velocity = lob(bag.make, bag.at, aim, me.y + 1.80 * size) + Vec3::new(self.dice(), 0.0, self.dice()) * (0.25 * (1.0 - self.skill));
                        bag.spin = Vec3::ZERO;
                        out.kicked = true;
                        self.hand = Hand::Threw(0.0);
                    }
                }
            }
            Hand::Threw(t) => {
                self.hand = if t > 0.55 { Hand::Empty } else { Hand::Threw(t + dt) };
                on = f32::from(u8::from(t < 0.12));
                to = me + v(-0.15, 1.12 + 0.6 * t.min(0.2), 0.50 + 0.2 * t.min(0.2)) * size;
            }
        }
        if self.with <= 0.0 {
            // From where the hand happens to be.
            let j = self.one.joints.arms[1][3];
            let p = self.one.build.palms[1];
            let q = out.body.rot[j];
            self.reach = self.palm(&out.body) - me;
            self.palm = [q * p.faces, q * p.fingers];
        }
        self.with = (self.with + (on - self.with).clamp(-dt / 0.38, dt / 0.30)).clamp(0.0, 1.0);
        // From the ground up to the waist it is carried, not jerked.
        let quick = if matches!(self.hand, Hand::Down) || matches!(self.hand, Hand::Has(t) if t < 0.8) { 8.0 } else { 45.0 };
        self.reach += (to - me - self.reach) * (1.0 - (-quick * dt).exp());
        for (now, to) in self.palm.iter_mut().zip([faces, fingers]) {
            *now = now.lerp(to, 1.0 - (-quick.min(14.0) * dt).exp()).normalize_or(to);
        }
        let [faces, fingers] = self.palm;
        if self.with > 0.0 {
            let share = ease(self.with);
            let g = &mut out.body;
            let rest = self.one.gesture(1, Sign::Rest, 0.0, g);
            let aim = self.one.palm_on(1, me + self.reach, faces, fingers, v(-0.7, -0.6, -0.6));
            self.one.arm_along(1, &[(rest, 1.0), (aim, share)], g);
            out.fingers[1].curl = 0.30 + 0.30 * share;
            if self.hand == Hand::Down && self.with > 0.97 {
                if self.palm(g).distance(to) < 0.03 {
                    self.hand = Hand::Has(0.0);
                    self.out = 1.0;
                } else {
                    self.deeper = (self.deeper + 0.25 * dt).min(0.30);
                }
            }
            if matches!(self.hand, Hand::Has(_)) {
                let palm = self.palm(g);
                let w = self.one.joints.arms[1][3];
                let n = g.rot[w] * self.one.build.palms[1].faces;
                let along = g.rot[w] * self.one.build.palms[1].fingers;
                let at = palm + n * (radius + 0.002) + along * (TIPS * self.out);
                bag.velocity = (at - bag.at) / dt.max(1e-4);
                bag.at = at;
            }
        }
    }

    fn palm(&self, g: &crate::skeleton::Globals) -> Vec3 {
        let j = self.one.joints.arms[1][3];
        g.pos[j] + g.rot[j] * self.one.build.palms[1].at
    }
}

/// Friends in a circle.
#[derive(Clone)]
pub struct Circle {
    pub players: Vec<Hacker>,
    pub now: Vec<Playing>,
    pub bag: Ball,
    pub homes: Vec<Vec3>,
    pub middle: Vec3,
    /// Whose it is.
    pub turn: usize,
    /// Kicks since it was last on the ground.
    pub rally: u32,
    want: Want,
    /// How often it was kicked by the one who has it.
    own: u32,
    seed: u32,
    n: u32,
    /// Which of them does as they are told, and what: somebody with keys. The
    /// steps under the bag are done for them.
    pub led: Option<(usize, Want)>,
    /// Who has had enough: they finish the kick they are at, and nobody sends
    /// them another.
    pub going: Option<usize>,
    /// So many kicks since they had it.
    without: u32,
}

/// Where `n` friends stand: arm's length apart and a bit, so that nobody
/// kicks anybody.
fn round(n: usize, middle: Vec3, first: f32) -> impl Iterator<Item = Vec3> {
    let n = n.max(1) as f32;
    let far = (0.85 / (std::f32::consts::PI / n).sin().max(0.5)).max(1.15).max(0.62 / (std::f32::consts::PI / n).sin());
    (0..n as usize).map(move |i| middle + Quat::from_rotation_y(first + std::f32::consts::TAU * i as f32 / n) * Vec3::Z * far)
}

impl Circle {
    /// Each with how good they are, from 0 to 1.
    #[must_use]
    pub fn new(who: Vec<(Build, f32)>, middle: Vec3, seed: u32) -> Self {
        let homes: Vec<Vec3> = round(who.len(), middle, 0.0).collect();
        let mut players: Vec<Hacker> = who
            .into_iter()
            .zip(&homes)
            .enumerate()
            .map(|(i, ((b, skill), at))| {
                let d = middle - *at;
                Hacker::new(b, *at, d.x.atan2(d.z), skill, seed.wrapping_mul(31).wrapping_add(i as u32))
            })
            .collect();
        let bag = Ball::of(Make::FOOTBAG, middle + Vec3::Y);
        if let Some(p) = players.first_mut() {
            p.give();
        }
        let now = vec![Playing::default(); players.len()];
        let mut it = Self { players, now, bag, homes, middle, turn: 0, rally: 0, want: Want::Watch, own: 0, seed, n: 0, led: None, going: None, without: 0 };
        it.want = Want::Serve(it.other());
        it
    }

    fn dice(&mut self) -> f32 {
        self.n += 1;
        (0.5 + 0.8 * chance(self.seed, self.n)).clamp(0.0, 0.999)
    }

    /// Makes the circle wider or narrower: everybody goes to the place that is
    /// next to where they are.
    fn make_room(&mut self) {
        let angle = |p: Vec3| (p - self.middle).x.atan2((p - self.middle).z);
        let mut order: Vec<usize> = (0..self.players.len()).collect();
        order.sort_by(|a, b| angle(self.players[*a].place().0).total_cmp(&angle(self.players[*b].place().0)));
        let Some(first) = order.first().map(|i| angle(self.players[*i].place().0)) else { return };
        // Turned so that nobody has far to go.
        let n = order.len() as f32;
        let off: f32 = order.iter().enumerate().map(|(k, i)| angle(self.players[*i].place().0) - first - std::f32::consts::TAU * k as f32 / n).sum();
        for (i, at) in order.into_iter().zip(round(self.players.len(), self.middle, first + off / n)) {
            self.homes[i] = at;
        }
    }

    /// One more plays, from where they stand. Their number.
    pub fn join(&mut self, who: Hacker) -> usize {
        self.homes.push(who.place().0);
        self.players.push(who);
        self.now.push(Playing::default());
        self.make_room();
        self.players.len() - 1
    }

    /// Number `i` has had enough; the ones after them move up. What they held
    /// falls.
    pub fn leave(&mut self, i: usize) -> Hacker {
        let who = self.players.remove(i);
        self.now.remove(i);
        self.homes.remove(i);
        let had = self.turn == i;
        if self.turn > i {
            self.turn -= 1;
        }
        self.led = match self.led {
            Some((k, w)) if k != i => Some((k - usize::from(k > i), w)),
            _ => None,
        };
        self.going = self.going.filter(|k| *k != i).map(|k| k - usize::from(k > i));
        self.make_room();
        if had && !self.players.is_empty() {
            self.pick_up();
        }
        who
    }

    /// Those who play on. Everybody, if that is nobody.
    fn staying(&self) -> impl Iterator<Item = usize> + use<> {
        let going = self.going.filter(|_| self.players.len() > 1);
        (0..self.players.len()).filter(move |i| Some(*i) != going)
    }

    /// It lies there: the nearest picks it up.
    fn pick_up(&mut self) {
        (self.rally, self.own) = (0, 0);
        let near = self.staying().min_by(|a, c| {
            let d = |i: usize| self.players[i].place().0.distance(self.bag.at) + if self.players[i].busy() { 1.0 } else { 0.0 };
            d(*a).total_cmp(&d(*c))
        });
        self.turn = near.unwrap_or(0);
        self.want = Want::Serve(self.other());
    }

    /// Whether somebody picks it up or throws it in now.
    #[must_use]
    pub fn serving(&self) -> bool {
        matches!(self.want, Want::Serve(_))
    }

    /// Somebody else's place.
    fn other(&mut self) -> Vec3 {
        let n = self.players.len();
        if n < 2 {
            return self.players.first().map_or(self.middle, |p| p.place().0);
        }
        // Who has keys is not left out for long.
        if let Some((l, _)) = self.led.filter(|l| l.0 != self.turn && self.going != Some(l.0) && self.without > 2) {
            return self.players[l].place().0;
        }
        // Round the circle from who has it, so that every one of them is as likely.
        let mut rest: Vec<usize> = self.staying().filter(|i| *i != self.turn).collect();
        if rest.is_empty() {
            return self.middle;
        }
        rest.sort_by_key(|i| (i + n - self.turn) % n);
        let k = (self.dice() * rest.len() as f32) as usize;
        self.players[rest[k]].place().0
    }

    fn next(&mut self) {
        let d = self.dice();
        let to = self.other();
        let alone = self.players.len() < 2;
        self.want = match self.own {
            0 if d < 0.40 => Want::Keep,
            1..=2 if d < 0.30 => Want::Keep,
            _ if d > 0.86 => Want::Stall(to),
            _ if alone => Want::Keep,
            _ => Want::To(to),
        };
    }

    pub fn step(&mut self, dt: f32) -> Touch {
        let t = self.turn;
        if let Some((l, want)) = self.led
            && l == t
            && !self.serving()
            && !self.players[t].busy()
        {
            self.want = if matches!(want, Want::To(_) | Want::Stall(_)) { want } else { Want::Keep };
        }
        let mut all = Touch::default();
        for i in 0..self.players.len() {
            let want = if i == t { self.want } else { Want::Watch };
            let touch = self.players[i].step(dt, want, &mut self.bag, i == t, self.homes[i], self.middle, &mut self.now[i]);
            if i == t {
                all |= touch;
            }
        }
        if self.now[t].kicked {
            self.rally += u32::from(!matches!(self.want, Want::Serve(_)));
            // Whose it is now: to whom it comes down nearest.
            let mut b = self.bag;
            for _ in 0..200 {
                if b.velocity.y < 0.0 && b.at.y < self.middle.y + 0.5 {
                    break;
                }
                b.step(1.0 / 100.0, self.middle.y, None);
            }
            let near = self.staying().min_by(|a, c| {
                let d = |i: usize| self.players[i].place().0.distance(b.at.with_y(self.middle.y));
                d(*a).total_cmp(&d(*c))
            });
            let to = near.unwrap_or(t);
            self.own = if to == t { self.own + 1 } else { 0 };
            self.turn = to;
            self.without = if self.led.is_some_and(|l| l.0 == to) { 0 } else { self.without + 1 };
            self.next();
        }
        if all.contains(Touch::FLOOR) && !matches!(self.want, Want::Serve(_)) {
            self.pick_up();
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strides::check::Watch;

    const DT: f32 = 1.0 / 60.0;

    #[test]
    fn a_lob_comes_down_where_it_should() {
        let to = Vec3::new(1.0, 0.5, 2.0);
        let v = lob(Make::FOOTBAG, Vec3::new(0.0, 0.5, 0.0), to, 1.8);
        let mut b = Ball { velocity: v, ..Ball::of(Make::FOOTBAG, Vec3::Y * 0.5) };
        let mut top = 0.0f32;
        while b.velocity.y > 0.0 || b.at.y > 0.5 {
            b.step(1.0 / 240.0, 0.0, None);
            top = top.max(b.at.y);
        }
        assert!(b.at.distance(to) < 0.05 && (top - 1.8).abs() < 0.03, "{} {top}", b.at);
    }

    /// They keep it going, better the better they are, with every kind of
    /// kick, and when it falls somebody picks it up.
    #[test]
    fn the_circle_keeps_it_up() {
        let mut found = [0; 4];
        let mut mean = vec![];
        for skill in [0.3, 0.95] {
            let (mut kicks, mut falls, mut best, mut serves) = (0, 0, 0, 0);
            for seed in 0..3 {
                let mut c = Circle::new((0..4).map(|i| (Build::plain(1.62 + 0.08 * i as f32), skill)).collect(), Vec3::ZERO, seed);
                let mut was = c.bag.at;
                let mut w: Vec<Watch> = (0..4).map(|_| Watch::default()).collect();
                for i in 0..60 * 90 {
                    let (rally, t) = (c.rally, c.turn);
                    let served = matches!(c.want, Want::Serve(_));
                    c.step(DT);
                    if c.now[t].kicked && !served {
                        kicks += 1;
                        if let Some(k) = c.players[t].last {
                            found[k as usize] += 1;
                        }
                    }
                    serves += usize::from(c.now[t].kicked && served);
                    falls += usize::from(c.rally < rally);
                    best = best.max(c.rally);
                    let jump = c.bag.at.distance(was) / DT;
                    assert!(jump < 14.0 || i == 0, "the bag jumps {jump} at {}", i as f32 * DT);
                    was = c.bag.at;
                    for (n, w) in w.iter_mut().enumerate() {
                        w.see(&c.players[n].one, &c.players[n].legs, &c.now[n].body);
                    }
                }
                for w in w {
                    println!("slide {:.2} hand {:.1} hips {:.1} foot off {:.3} pain {:.2} under {:.3}", w.slide, w.fast, w.jerk, w.off, w.pain, w.under);
                    // Who runs after it slides a little.
                    let k = if skill > 0.9 { 1.0 } else { 3.0 };
                    assert!(w.slide < 0.5 * k && w.off < 0.15 * k && w.jerk < 2.5 * k && w.fast < 14.0 && w.under > -0.01);
                }
            }
            println!("skill {skill}: {kicks} kicks, {falls} falls, best {best}, {serves} serves");
            mean.push(kicks as f32 / serves.max(1) as f32);
        }
        println!("inside, outside, toes, knee: {found:?}; kicks a serve {mean:?}");
        assert!(mean[1] > 2.0 * mean[0] && mean[1] > 5.0 && found.iter().all(|n| *n > 0));
    }

    /// Whoever has had enough is free to go soon, whenever that is.
    #[test]
    fn nobody_kicks_it_to_who_leaves() {
        let mut waits = vec![];
        for seed in 0..40 {
            let mut c = Circle::new((0..3).map(|_| (Build::plain(1.75), 0.9)).collect(), Vec3::ZERO, seed);
            let me = c.join(Hacker::new(Build::plain(1.8), Vec3::new(1.2, 0.0, 1.6), -2.5, 0.9, 9));
            for _ in 0..900 + 37 * seed {
                c.led = Some((me, Want::Keep));
                c.step(DT);
            }
            c.going = Some(me);
            let mut t = 0;
            while c.players[me].busy() && t < 60 * 20 {
                c.led = Some((me, Want::To(c.players[0].place().0)));
                c.step(DT);
                t += 1;
            }
            waits.push(t as f32 * DT);
            c.leave(me);
            assert!(c.going.is_none() && c.players.len() == 3);
        }
        waits.sort_by(f32::total_cmp);
        println!("free after {:.1} s, at most {:.1}", waits[20], waits[39]);
        assert!(waits[39] < 4.0, "{waits:?}");
    }

    /// Somebody joins three friends: the circle makes room, they kick it on to
    /// whom they like, and it goes on without them.
    #[test]
    fn somebody_joins_the_circle() {
        let mut c = Circle::new((0..3).map(|_| (Build::plain(1.75), 0.9)).collect(), Vec3::ZERO, 4);
        for _ in 0..600 {
            c.step(DT);
        }
        let me = c.join(Hacker::new(Build::plain(1.8), Vec3::new(1.2, 0.0, 1.6), -2.5, 0.9, 9));
        let (mut kept, mut sent) = (0, 0);
        for i in 0..60 * 120 {
            let to = c.players[1].place().0;
            c.led = Some((me, if i % 600 < 300 { Want::Watch } else { Want::To(to) }));
            let was: Vec<Vec3> = c.players.iter().map(|p| p.place().0).collect();
            let turn = c.turn;
            c.step(DT);
            if turn == me && c.now[me].kicked && !c.serving() {
                if c.turn == me { kept += 1 } else { sent += 1 }
            }
            for (a, p) in was.iter().zip(&c.players) {
                assert!(a.distance(p.place().0) < 0.12, "jumps");
            }
        }
        let gap = (0..4).flat_map(|a| (0..a).map(move |b| (a, b))).map(|(a, b)| c.players[a].place().0.distance(c.players[b].place().0)).fold(f32::MAX, f32::min);
        println!("kept it {kept} times, sent it on {sent} times; nearest two {gap:.2} m apart");
        assert!(kept > 3 && sent > 3 && gap > 0.8);
        c.leave(me);
        let mut kicks = 0;
        for _ in 0..60 * 30 {
            c.step(DT);
            kicks += usize::from(c.now.iter().any(|n| n.kicked));
        }
        assert!(c.players.len() == 3 && kicks > 8, "{kicks}");
    }
}
