// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Ice hockey: a puck, sticks held in two hands, and a goal, on skates
//! ([`crate::ice`]).
//!
//! The puck slides by itself; only a blade that touches it changes its way.
//! Whoever carries it taps it from side to side, each time just so hard that
//! it is where the blade is next. A pass and a wrist shot sweep it along on
//! the blade from behind the body to ahead of it, a slap shot winds up and
//! hits it. The hands hold the stick wherever the blade has to be, and the
//! rest of the body follows.
//!
//! ```
//! use bevy_math::Vec3;
//! use foreplay_motion::ball::{Ball, Goal, Make};
//! use foreplay_motion::duo::Build;
//! use foreplay_motion::hockey::{Skater, Want, Icing};
//! let goal = Goal::hockey(Vec3::Z * 12.0, std::f32::consts::PI);
//! let mut me = Skater::new(Build::plain(1.8), Vec3::ZERO, 0.0, 1.0, 1);
//! let mut puck = Ball::of(Make::PUCK, Vec3::new(-0.2, 0.0127, 2.0));
//! let (mut now, mut scored) = (Icing::default(), false);
//! for _ in 0..60 * 5 {
//!     let want = if now.stick.shots == 0 { Want::Shoot(goal.mouth(0.6, 0.5)) } else { Want::Watch };
//!     scored |= me.step(1.0 / 60.0, want, &mut puck, true, &[goal], &mut now).contains(foreplay_motion::ball::Touch::GOAL);
//! }
//! assert!(scored);
//! ```

mod teams;
pub use teams::{Match, Phase};

use crate::ball::{Ball, GRAVITY, Goal, Make, Touch};
use crate::duo::{Build, Fingers};
use crate::ice::{Edge, Runners, Skates};
use crate::limbs::{Aim, One, Shaft, ease};
use crate::own::smooth;
use crate::skeleton::{Globals, wrap_pi};
use crate::soccer::chance;
use bevy_math::{Mat3, Quat, Vec2, Vec3};

/// What somebody means to do.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Want {
    #[default]
    Watch,
    /// Skates with this velocity.
    Skate(Vec3),
    /// Goes for the puck, or waits for it when it comes.
    Take,
    /// Skates with it at the stick.
    Carry(Vec3),
    /// Sends it over the ice to somebody here.
    Pass(Vec3),
    /// A wrist shot at this place.
    Shoot(Vec3),
    /// A slap shot.
    Slap(Vec3),
}

/// A stick in the hands.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stick {
    /// The middle of the blade's lower edge.
    pub blade: Vec3,
    /// From the heel of the blade to its toe.
    pub toe: Vec3,
    /// From the heel up along the shaft.
    pub up: Vec3,
    /// Pucks sent with it so far.
    pub shots: u32,
}

impl Stick {
    /// Half the blade, for somebody of any size.
    pub const HALF: f32 = 0.15;
    pub const THICK: f32 = 0.0135;
    /// The shaft, as a hand closes round it.
    pub const SHAFT: f32 = 0.0145;

    #[must_use]
    pub fn heel(&self) -> Vec3 {
        self.blade - self.toe * Self::HALF
    }

    /// The end of the shaft, for somebody who is `size` times 1.75 m.
    #[must_use]
    pub fn butt(&self, size: f32) -> Vec3 {
        self.heel() + self.up * Self::long(size)
    }

    /// From the heel to the end of the shaft.
    #[must_use]
    pub fn long(size: f32) -> f32 {
        LONG * size + 0.05
    }

    /// Cosine of the angle between shaft and blade: a stick does not bend at
    /// its heel.
    pub const LIE: f32 = -0.5;

    /// Where a model of it goes: the heel, with Y up the shaft and the toe of
    /// the blade ahead and down, [`Stick::LIE`] from Y. X is the forehand of
    /// who shoots right.
    #[must_use]
    pub fn frame(&self) -> (Vec3, Quat) {
        let ahead = self.toe.reject_from_normalized(self.up).normalize_or(self.up.any_orthonormal_vector());
        let toe = self.up * Self::LIE + ahead * (1.0 - Self::LIE * Self::LIE).sqrt();
        // Slid along the hands until its lowest point is where it was.
        let low = (2.0 * Self::HALF * toe.y).min(0.0);
        let slide = ((self.blade.y - self.heel().y - low) / self.up.y.max(0.35)).clamp(-0.06, 0.06);
        (self.heel() + self.up * slide, Quat::from_mat3(&Mat3::from_cols(self.up.cross(ahead), self.up, ahead)))
    }
}

/// From the heel to the upper hand.
const LONG: f32 = 1.20;
/// From the middle of the blade to a puck that lies at it.
const AT: f32 = 0.046;

/// Somebody at this moment.
#[derive(Clone, Debug, Default)]
pub struct Icing {
    pub body: Globals,
    pub fingers: [Fingers; 2],
    /// How far each hand has let go of the stick, 0 to 1.
    pub free: [f32; 2],
    pub stick: Stick,
    pub edges: Option<[Edge; 2]>,
    /// The blade met the puck just now.
    pub touched: bool,
    /// It was the pass or the shot that was asked for.
    pub sent: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Do {
    /// Nothing with the puck.
    Free,
    /// It has just come and is slowed down on the blade: since when, where
    /// it is and how fast, as seen from the body.
    Cup { t: f32, at: Vec3, velocity: Vec3 },
    /// Tapped to and fro: since the last touch, until the next, and from
    /// which side to which it goes.
    Tap { t: f32, beat: f32, from: f32, to: f32 },
    Send(Send),
}

/// A pass or a shot: 0 is when the puck leaves.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Send {
    t: f32,
    slap: bool,
    to: Vec3,
    /// How fast.
    speed: f32,
    /// Where the puck was when it began, as seen from the body.
    from: Vec3,
    /// The way of the blade as seen from somebody who goes along, and how
    /// fast it is at the end.
    way: Vec3,
    fast: f32,
    /// What the puck gets.
    velocity: Vec3,
}

/// Seconds of a sweep back, of a wind up and of what comes after.
const BACK: f32 = 0.30;
const WIND: f32 = 0.52;
const SLAP: f32 = 0.15;
const AFTER: f32 = 0.55;
/// Seconds in which the hands go on to the follow-through.
const OPENS: f32 = 0.18;
/// How far a blade rises, in body sizes, until the hands follow it.
const LIFT: f32 = 0.45;

/// Somebody who plays.
#[derive(Clone)]
pub struct Skater {
    one: One,
    legs: Skates,
    pub skill: f32,
    /// The lower hand on the stick: the side they shoot from.
    pub low: usize,
    seed: u32,
    n: u32,
    now: Do,
    /// The blade as seen from the body, the way its toe points there, and how
    /// much it is with the puck.
    blade: Vec3,
    toe: f32,
    with: f32,
    hands: Vec3,
    /// How fast the blade moves as seen from the body.
    pace: f32,
    /// How far the upper hand is out ahead to have room, and how that changes.
    push: [Vec3; 2],
    grip: f32,
    /// How far each hand is turned round the shaft.
    roll: [f32; 2],
    /// How the joints of the arms were turned.
    turns: [Option<[Quat; 4]>; 2],
    twist: f32,
    /// How much the lower hand lets go of the stick: who races without the
    /// puck pumps with that arm.
    loose: f32,
    shots: u32,
    rest: f32,
    /// How long the puck has been between the feet.
    under: f32,
}

impl Skater {
    #[must_use]
    pub fn new(build: Build, at: Vec3, yaw: f32, skill: f32, seed: u32) -> Self {
        let mut one = One::new(build);
        one.calm = true;
        let legs = Skates::new(at, yaw, one.build.size);
        Self {
            one,
            legs,
            skill,
            low: 1,
            seed,
            n: 0,
            now: Do::Free,
            blade: Vec3::new(-0.22, 0.0, 0.85),
            toe: 0.5,
            with: 0.0,
            hands: Vec3::new(0.2, 1.0, 0.4),
            pace: 0.0,
            push: [Vec3::ZERO; 2],
            grip: 0.27,
            roll: [1.4, 1.2],
            turns: [None; 2],
            twist: 0.0,
            loose: 0.0,
            shots: 0,
            rest: 0.0,
            under: 0.0,
        }
    }

    /// Changes what is under the boots: wheels for roller hockey.
    #[must_use]
    pub fn on(mut self, runners: Runners) -> Self {
        self.legs.put_on(runners);
        self
    }

    /// What they skate on.
    #[must_use]
    pub fn runners(&self) -> Runners {
        self.legs.runners()
    }

    #[must_use]
    pub fn place(&self) -> (Vec3, f32, Vec3) {
        (self.legs.at, self.legs.yaw, self.legs.velocity)
    }

    /// On the way of a pass or a shot.
    #[must_use]
    pub fn busy(&self) -> bool {
        matches!(self.now, Do::Send(_))
    }

    /// The puck is at the stick.
    #[must_use]
    pub fn has(&self) -> bool {
        matches!(self.now, Do::Tap { .. }) || matches!(self.now, Do::Send(s) if s.t < 0.0)
    }

    fn dice(&mut self) -> f32 {
        self.n += 1;
        chance(self.seed, self.n)
    }

    /// Nobody goes through the boards.
    pub fn stay_in(&mut self, rink: &Rink) {
        let (deep, n) = rink.inside(self.legs.at);
        let into = -self.legs.velocity.dot(n);
        if deep < 0.45 && into > 0.0 {
            self.legs.velocity += n * into;
        }
        if deep < 0.35 {
            self.legs.shift_by(n * (0.35 - deep).min(0.02));
        }
    }

    /// -1 for who has the right hand low.
    fn side(&self) -> f32 {
        if self.low == 1 { -1.0 } else { 1.0 }
    }

    /// Where the puck is best, as seen from the body.
    fn spot(&self) -> Vec3 {
        Vec3::new(0.14 * self.side(), 0.0, 0.96) * self.one.build.size
    }

    /// `dt` seconds later. Only who has the puck as `ours` moves it.
    pub fn step(&mut self, dt: f32, want: Want, puck: &mut Ball, ours: bool, goals: &[Goal], out: &mut Icing) -> Touch {
        (out.touched, out.sent) = (false, false);
        self.rest = (self.rest - dt).max(0.0);
        self.legs.gaze = puck.at;
        if !ours && !matches!(self.now, Do::Send(s) if s.t >= 0.0) {
            self.now = Do::Free;
        }
        let (wish, face) = self.go(want, puck, ours);
        if let (Do::Tap { .. }, Want::Pass(to) | Want::Shoot(to) | Want::Slap(to)) = (self.now, want) {
            self.begin(want, to, puck);
        }
        let swing = self.brace();
        // With the puck they turn no faster than it can follow.
        self.legs.nimble = if self.has() { 2.4 } else { 6.0 };
        self.legs.step(dt, wish, face);
        let was = self.blade;
        let touch = self.play(dt, puck, ours, goals, out);
        let (at, yaw) = (self.legs.at, Quat::from_rotation_y(self.legs.yaw));
        // Where the blade is without a puck: low over the ice, ahead.
        if self.with < 1.0 && !matches!(self.now, Do::Send(_)) {
            // In one hand, it is far out ahead.
            let (loose, back) = (smooth(self.loose), self.legs.pumped(self.low));
            let rest = Vec3::new(0.24 * self.side(), 0.015, 0.94).lerp(Vec3::new(0.08 * self.side(), 0.02 + 0.05 * back, 1.55 - 0.19 * back), loose);
            let rest = rest * self.one.build.size;
            let goal = if ours && !matches!(want, Want::Watch | Want::Skate(_)) { self.meet(puck) } else { rest };
            // Quicker for one that is about to be there.
            let soon = (puck.at - self.legs.at).with_y(0.0).length() < 2.5 * self.one.build.size;
            self.blade += (goal - self.blade) * (1.0 - (-if ours && soon { 24.0 } else { 11.0 } * dt).exp());
            self.toe += (0.45 * self.side() - self.toe) * (1.0 - (-9.0 * dt).exp());
        }
        if !matches!(self.now, Do::Send(_)) {
            // As quick as hands are, and as far as they reach.
            let size = self.one.build.size;
            let c = Vec3::new(0.10 * self.side(), 0.0, 0.82) * size;
            let to = c + (self.blade - c).clamp_length_max((0.55 + 0.20 * smooth(self.loose)) * size);
            self.blade = was + (to - was).clamp_length_max((self.pace + 60.0 * dt).min(8.0) * dt);
        }
        self.pace = self.blade.distance(was) / dt.max(1e-4);
        // Whoever races after something far away has one hand on the stick.
        let races = self.legs.velocity.length() > 4.6 && self.legs.pushes() > 0.6 && matches!(self.now, Do::Free);
        let races = races && (!ours || (puck.at - at).with_y(0.0).length() > 3.5 * self.one.build.size);
        self.loose = (self.loose + if races { dt / 0.40 } else { -dt / 0.28 }).clamp(0.0, 1.0);
        self.legs.pump[self.low] = smooth(self.loose);
        self.legs.stick = self.side();
        self.legs.bend = Vec3::new(0.16 + 0.06 * swing, self.side() * (0.10 + 0.06 * swing), self.twist - 0.22 * self.side());
        self.legs.pose(dt, &self.one, &mut out.body);
        self.shots += u32::from(out.sent);
        let blade = at + yaw * self.blade;
        out.stick = self.hold(dt, blade, &mut out.body);
        out.stick.shots = self.shots;
        out.edges = Some(self.legs.edges());
        let closed = Fingers { curl: 0.85, ..Fingers::default() };
        out.fingers = [closed; 2];
        out.free = [0.0; 2];
        out.free[self.low] = smooth(self.loose);
        out.fingers[self.low].curl = 0.85 - 0.40 * smooth(self.loose);
        touch
    }

    /// Which way to skate, and to face when they stand.
    fn go(&self, want: Want, puck: &Ball, ours: bool) -> (Vec3, Option<f32>) {
        let (at, yaw, velocity) = self.place();
        let look = |p: Vec3| {
            let d = (p - at).with_y(0.0);
            (d.length() > 0.3).then(|| d.x.atan2(d.z))
        };
        if let Do::Send(s) = self.now {
            // Side on to where it goes.
            let way = (s.to - at).with_y(0.0);
            let turn = if s.slap { 0.85 } else { 0.50 } * self.side() * (1.0 - smooth((s.t + 0.05) / 0.4));
            return (velocity * 0.98, Some(way.x.atan2(way.z) + turn));
        }
        match want {
            Want::Skate(v) => (v, None),
            // Slowly they may go any way without turning.
            Want::Carry(v) if self.has() => (v, (v.length() < Skates::SHUFFLE).then_some(yaw)),
            Want::Pass(to) | Want::Shoot(to) | Want::Slap(to) if self.has() => {
                // Turns to it first.
                let d = (to - at).with_y(0.0).normalize_or(Vec3::Z);
                // A tight turn is a slow one.
                let off = wrap_pi(d.x.atan2(d.z) - yaw).abs();
                (d * velocity.length().clamp(1.2, 5.0 - 2.6 * smooth(off / 1.6)), look(to))
            }
            Want::Watch => (Vec3::ZERO, look(puck.at)),
            _ if ours && matches!(self.now, Do::Cup { .. }) => (velocity, look(puck.at)),
            _ if ours => {
                // Where it can be met, sooner or later.
                let spot = self.spot();
                let mut b = *puck;
                for i in 1..=40 {
                    b.step(0.05, at.y, None);
                    let t = i as f32 * 0.05;
                    let to = (b.at - at).with_y(0.0);
                    if to.length() - spot.z < covers(velocity, to, t) {
                        break;
                    }
                }
                let to = (b.at - at).with_y(0.0);
                let far = to.length();
                let fast = puck.velocity.with_y(0.0);
                let near = (far - 0.75).max(0.0);
                let comes = -fast.dot((puck.at - at).with_y(0.0).normalize_or(Vec3::Z));
                if comes > 2.5 && near < 1.0 {
                    // Let it come.
                    return (Vec3::ZERO, look(puck.at));
                }
                let way = to.normalize_or(Quat::from_rotation_y(yaw) * Vec3::Z);
                (way * (near * 1.9 + 0.7).min(6.5), look(puck.at))
            }
            _ => (Vec3::ZERO, look(puck.at)),
        }
    }

    /// Where the blade waits for a puck, as seen from the body.
    fn meet(&self, puck: &Ball) -> Vec3 {
        let (at, yaw, velocity) = self.place();
        let size = self.one.build.size;
        let turn = Quat::from_rotation_y(-yaw);
        let p = turn * (puck.at - at).with_y(0.0);
        let v = turn * (puck.velocity - velocity).with_y(0.0);
        let spot = self.spot();
        // The nearest it comes to where it is best.
        let t = if v.length() > 0.4 { ((spot - p).dot(v) / v.length_squared()).clamp(0.0, 1.0) } else { 0.0 };
        let q = p + v * t;
        let c = Vec3::new(0.15 * self.side(), 0.0, 0.80) * size;
        let off = (q - c).clamp_length_max(0.52 * size);
        // Behind it, on the way it comes.
        let back = if v.length() > 0.4 { v.normalize() * AT } else { Vec3::new(0.0, 0.0, -AT) };
        c + off + back + Vec3::Y * 0.004
    }

    /// Feet and trunk for a shot; how much of it.
    fn brace(&mut self) -> f32 {
        let s = self.side();
        let ahead = 1 - self.low;
        let Do::Send(d) = self.now else {
            self.legs.brace = (0.0, ahead);
            self.legs.shift *= 0.92;
            self.twist *= 0.90;
            return 0.0;
        };
        let k = if d.slap { 1.0 } else { ((d.speed - 6.0) / 12.0).clamp(0.25, 0.8) };
        self.legs.brace = (if d.t < 0.30 { 1.0 } else { 0.0 }, ahead);
        let back = if d.slap { -0.32 } else { -0.14 };
        // Weight on the hind foot, then through to the other; the trunk opens
        // and closes a little before the hands.
        let through = smooth((d.t - back) / 0.30);
        let on = smooth((d.t + if d.slap { WIND + SLAP } else { BACK + 0.1 }) / 0.28) * (1.0 - smooth((d.t - 0.22) / 0.33));
        let goal = (-0.8 + 1.8 * through) * k * on;
        self.legs.shift += (goal - self.legs.shift) * 0.3;
        let goal = s * (0.55 - 0.95 * through) * k * on;
        self.twist += (goal - self.twist) * 0.35;
        on * k
    }

    fn begin(&mut self, want: Want, to: Vec3, puck: &Ball) {
        let (at, yaw, velocity) = self.place();
        if !to.is_finite() || !at.is_finite() || !puck.at.is_finite() {
            return;
        }
        let d = (to - at).with_y(0.0);
        // Not over the shoulder.
        if wrap_pi(d.x.atan2(d.z) - yaw).abs() > 0.9 {
            return;
        }
        let far = d.length().max(0.0);
        let (slap, speed) = match want {
            // It gets there with some speed left.
            Want::Pass(_) => (false, (30.0 + 1.6 * far).sqrt().clamp(5.0, 13.0) + 0.12 * far),
            Want::Slap(_) => (true, 27.0),
            _ => (false, 18.0),
        };
        let from = Quat::from_rotation_y(-yaw) * (puck.at - at).with_y(0.0);
        let miss = (1.0 - self.skill).max(0.0) * if slap { 1.3 } else { 1.0 };
        let wide = Vec3::new(self.dice(), 0.5 * self.dice(), self.dice()) * (miss * 0.11 * far);
        // A pass to somebody close by goes to them and on: it needs a way to go.
        let to = if matches!(want, Want::Pass(_)) { to + d.normalize_or_zero() * (3.0 - far).max(0.0) + wide.with_y(0.0) * 0.6 } else { (to + wide).with_y((to.y + wide.y).max(at.y + 0.02)) };
        let t = if slap { -WIND - SLAP } else { -BACK - 1.6 / speed };
        let mut it = Send { t, slap, to, speed, from, way: Vec3::Z, fast: speed, velocity: Vec3::ZERO };
        it.aim(self.legs.at + velocity * -t + Vec3::Y * Make::PUCK_HIGH, velocity, matches!(want, Want::Pass(_)));
        self.now = Do::Send(it);
    }

    /// Where the middle of the swing is, as seen from the body.
    fn tee(&self, s: &Send) -> Vec3 {
        let size = self.one.build.size;
        let c = if s.slap { Vec3::new(0.40, 0.0, 0.72) } else { Vec3::new(0.36, 0.0, 0.70) };
        c * Vec3::new(self.side(), 1.0, 1.0) * size
    }

    /// What the blade and the puck do.
    fn play(&mut self, dt: f32, puck: &mut Ball, ours: bool, goals: &[Goal], out: &mut Icing) -> Touch {
        let (at, yaw, velocity) = self.place();
        let (turn, back) = (Quat::from_rotation_y(yaw), Quat::from_rotation_y(-yaw));
        let size = self.one.build.size;
        let s = self.side();
        let floor = at.y;
        let mut touch = Touch::default();
        let see = |p: Vec3| back * (p - at).with_y(0.0);
        match self.now {
            Do::Free => {
                self.with = (self.with - dt / 0.2).max(0.0);
                if !ours {
                    return touch;
                }
                let was = puck.at;
                touch = puck.step_among(dt, floor, goals);
                if self.rest > 0.0 || puck.at.y > floor + 0.08 {
                    return touch;
                }
                // Between the feet no stick gets to it: a skate sends it out
                // to where the blade is.
                let p = see(puck.at);
                let under = p.z < 0.42 * size && p.length() < 0.62 * size && (puck.velocity - velocity).length() < 2.0;
                self.under = if under { self.under + dt } else { 0.0 };
                if self.under > 0.22 {
                    self.under = 0.0;
                    puck.velocity = velocity + turn * (self.spot() - p).with_y(0.0) * 2.4;
                }
                // Whether it ran into the blade.
                let blade = at + turn * self.blade;
                let a = was + velocity * dt;
                let ab = (puck.at - a).with_y(0.0);
                let x = if ab.length() > 1e-4 { ((blade - a).with_y(0.0).dot(ab) / ab.length_squared()).clamp(0.0, 1.0) } else { 1.0 };
                let near = a + ab * x;
                // Any part of the blade will do.
                let toe = turn * Quat::from_rotation_y(self.toe) * Vec3::Z;
                let along = (near - blade).with_y(0.0).dot(toe).clamp(-0.8 * Stick::HALF, 0.8 * Stick::HALF);
                if near.with_y(0.0).distance((blade + toe * along).with_y(0.0)) < AT + 0.05 {
                    let v = back * (puck.velocity - velocity).with_y(0.0);
                    self.now = Do::Cup { t: 0.0, at: see(near), velocity: v.clamp_length_max(9.0) };
                    puck.at = near.with_y(floor + Make::PUCK_HIGH);
                    puck.velocity = velocity;
                    out.touched = true;
                }
            }
            Do::Cup { t, at: p, velocity: v } => {
                // The blade gives way, and the puck lies still at it.
                let keep = (-17.0 * dt).exp();
                let q = p + v * ((1.0 - keep) / 17.0);
                let (t, v) = (t + dt, v * keep);
                let behind = if v.length() > 0.3 { v.normalize() } else { Vec3::new(s, 0.0, 0.0) };
                let to = q + behind * AT + Vec3::Y * 0.003;
                self.with = 1.0;
                self.blade += (to - self.blade).clamp_length_max((1.2 + v.length() * 1.5) * dt);
                let along = behind.x.atan2(behind.z);
                self.toward(dt, along - std::f32::consts::FRAC_PI_2 * s, 12.0);
                let world = (at + turn * q).with_y(floor + Make::PUCK_HIGH);
                puck.velocity = (world - puck.at) / dt.max(1e-4);
                puck.at = world;
                self.now = Do::Cup { t, at: q, velocity: v };
                if t > 0.16 {
                    puck.velocity = velocity + turn * v;
                    let from = s;
                    self.tap(puck, from);
                }
            }
            Do::Tap { t, beat, from, to } => {
                touch = puck.step_among(dt, floor, goals);
                let t = t + dt;
                let p = see(puck.at);
                let far = p.distance(self.spot());
                if far > 0.95 * size || puck.at.y > floor + 0.1 {
                    // It got away.
                    self.now = Do::Free;
                    return touch;
                }
                let u = (t / beat).min(1.0);
                // Over the puck to its other side, in time for it.
                let x = smooth((u - 0.12) / 0.66);
                let off = Vec3::new((from + (to - from) * x) * AT, 0.0, 0.0);
                let up = 0.050 * (std::f32::consts::PI * ((u - 0.12) / 0.66).clamp(0.0, 1.0)).sin();
                self.with = (self.with + dt / 0.12).min(1.0);
                let goal = p + off + Vec3::Y * (up + 0.003);
                self.blade = self.blade.lerp(goal, smooth(self.with));
                self.toward(dt, 0.30 * s + 0.28 * (from + (to - from) * x), 14.0);
                self.now = Do::Tap { t, beat, from, to };
                if t < beat && t > 0.12 && far > 0.42 * size {
                    // They turned or stopped otherwise than they meant to:
                    // back with it, from the side it is on.
                    out.touched = true;
                    self.with = 0.4;
                    self.tap(puck, (p.x - self.spot().x).signum());
                } else if t >= beat {
                    out.touched = true;
                    self.tap(puck, to);
                }
            }
            Do::Send(mut d) => {
                let was = d.t;
                d.t += dt;
                let tee = self.tee(&d);
                // The way is known in the world; the body turns under it.
                let way = back * d.way;
                let fast = if d.fast.is_finite() { d.fast.max(3.0) } else { 3.0 };
                let sweep = 1.6 / fast;
                let (blade, holds) = d.blade(tee, way, s, size, sweep);
                let face = way.x.atan2(way.z);
                if holds && was < 0.0 {
                    let q = blade + way * AT;
                    let share = smooth((d.t + BACK + sweep) / 0.12);
                    let q = d.from.lerp(q, share);
                    self.blade = self.blade.lerp(q - way * AT + Vec3::Y * 0.002, smooth((d.t + BACK + sweep) / 0.10));
                    if d.t < 0.0 {
                        let world = (at + turn * q).with_y(floor + Make::PUCK_HIGH);
                        puck.velocity = (world - puck.at) / dt.max(1e-4);
                        puck.at = world;
                    }
                } else {
                    let k = if d.t < 0.0 { 1.0 - (-26.0 * dt).exp() } else { 1.0 };
                    let k = if d.slap && d.t > -SLAP { 1.0 } else { k };
                    self.blade = self.blade.lerp(blade, k);
                }
                if d.slap && d.t < 0.0 {
                    // It lies there and goes along.
                    let goal = at + turn * (tee + way * AT);
                    let off = (goal - puck.at).with_y(0.0);
                    puck.velocity = velocity + off * (5.0 * smooth((d.t + WIND + SLAP) / 0.2));
                    touch = puck.step_among(dt, floor, goals);
                }
                self.toward(dt, face - std::f32::consts::FRAC_PI_2 * -s, 16.0);
                if was < 0.0 && d.t >= 0.0 {
                    d.aim(puck.at, velocity, d.velocity.y == 0.0 && !d.slap && d.speed < 14.5);
                    puck.velocity = d.velocity;
                    puck.spin = Vec3::Y * (-22.0 * s);
                    touch = puck.step_among(d.t, floor, goals);
                    (out.touched, out.sent) = (true, true);
                    self.rest = 0.5;
                } else if d.t >= dt && ours {
                    touch = puck.step_among(dt, floor, goals);
                }
                self.with = 1.0;
                self.now = Do::Send(d);
                if d.t > AFTER {
                    self.now = Do::Free;
                    self.with = 0.6;
                }
            }
        }
        touch
    }

    /// Turns the toe of the blade to this yaw, as seen from the body.
    fn toward(&mut self, dt: f32, yaw: f32, quick: f32) {
        self.toe += wrap_pi(yaw - self.toe) * (1.0 - (-quick * dt).exp());
    }

    /// The blade is at the `from` side of the puck and sends it over.
    fn tap(&mut self, puck: &mut Ball, from: f32) {
        let (at, yaw, velocity) = self.place();
        let fast = velocity.length();
        let quick = smooth(fast / 5.0);
        let beat = 0.36 + 0.22 * quick + 0.04 * self.dice();
        let to = -from;
        let size = self.one.build.size;
        // Where the body is by then.
        let turning = self.legs.turning();
        let spin = self.legs.spin();
        let half = Quat::from_rotation_y(0.5 * turning * beat);
        let there = at + half * velocity * beat;
        let wide = 0.15 - 0.05 * quick;
        // On the side it was pushed to, that is where the blade waits.
        let spot = self.spot() + Vec3::new(to * wide, 0.0, 0.10 * quick) * size;
        let goal = there + Quat::from_rotation_y(yaw + spin * beat) * spot;
        let d = (goal - puck.at).with_y(0.0);
        let far = d.length();
        // As it slows down on the way.
        let v = far / beat + 0.5 * (puck.make.roll + puck.make.creep * far / beat) * beat;
        puck.velocity = d.normalize_or_zero() * v;
        self.now = Do::Tap { t: 0.0, beat, from, to };
    }

    /// Both hands on the stick, so that its blade is at `blade`.
    fn hold(&mut self, dt: f32, blade: Vec3, g: &mut Globals) -> Stick {
        let size = self.one.build.size;
        let (at, yaw, _) = self.place();
        let turn = Quat::from_rotation_y(yaw);
        let s = self.side();
        let top = 1 - self.low;
        let stand = self.legs.runners().stand();
        let toe = turn * Quat::from_rotation_y(self.toe) * Vec3::Z;
        // The upper hand is by the hip on the other side, further out for
        // what is further away.
        let swing = if let Do::Send(d) = self.now { smooth((d.t + 0.35) / 0.2) * (1.0 - smooth((d.t - 0.2) / 0.3)) } else { 0.0 };
        let near = Vec3::new(-0.19 * s, 0.84 + stand / size, 0.24 + 0.18 * swing) * size;
        // In one hand it is as high as the hips, and drawn back up to the chest
        // when the other arm comes ahead: from film.
        let back = self.legs.pumped(self.low);
        let race = Vec3::new(-0.15 * s, 0.69 + 0.10 * back, 0.60 - 0.22 * back) * size;
        let near = near.lerp(race, smooth(self.loose));
        // It goes along a little with the blade, and with the chest, but
        // stays clear of the ribs.
        let mut near = near + (self.blade - self.spot()) * Vec3::new(0.18, 0.10, 0.10) + self.legs.leans().with_y(0.0) * (0.35 * size);
        near.x = near.x.clamp(-0.24 * size, 0.24 * size);
        near.z = near.z.max(0.27 * size);
        // Wound up, it is before the chest.
        let wound = if let Do::Send(d) = self.now { if d.slap { smooth((d.t + WIND + SLAP) / 0.35) * (1.0 - smooth((d.t + SLAP) / 0.16)) } else { 0.0 } } else { 0.0 };
        let near = near.lerp(Vec3::new(0.06 * s, 1.06 + stand / size, 0.46) * size, wound);
        // And after the puck the arms reach out behind it.
        let after = if let Do::Send(d) = self.now { smooth(d.t / OPENS) * (1.0 - smooth((d.t - AFTER + 0.22) / 0.20)) } else { 0.0 };
        // The upper one stays at the chest, well under the chin.
        let near = near.lerp(Vec3::new(-0.08 * s, 0.92 + stand / size, 0.46) * size, after);
        self.hands += (near - self.hands) * (1.0 - (-16.0 * dt).exp());
        let heel = blade - toe * Stick::HALF;
        // It is as far from the blade as the shaft is long, so it comes up when
        // the blade is near; never into the chest.
        let mut from = turn.inverse() * (heel - at);
        // Up in the air it is the blade that goes further out, not the hand up
        // to the chin.
        let lifted = smooth((from.y / size - 0.12) / LIFT);
        from = from.lerp(self.hands + (from - self.hands).normalize_or(Vec3::NEG_Y) * (LONG * size), wound.max(after).max(lifted));
        let heel = at + turn * from;
        let blade = heel + toe * Stick::HALF;
        let reach = |hand: Vec3| from + (hand - from).normalize_or(Vec3::Y) * (LONG * size);
        // Who bends over the puck has the shoulder over the hand: the hand goes
        // ahead then, so that the elbow stays open and the forearm off the belly.
        let over = turn.inverse() * (g.pos[self.one.joints.arms[top][1]] - at);
        let rest = reach(self.hands);
        // One hand alone may fold its elbow more.
        let room = ROOM * size * (1.0 - 0.35 * smooth(self.loose));
        let mut hand = rest;
        for _ in 0..8 {
            let d = hand - over;
            let ahead = (room - (d.x * d.x + d.y * d.y) / room).max(0.0);
            hand.z = hand.z.max(0.27 * size).max(over.z + ahead);
            hand = reach(hand);
        }
        // Ahead and up go together, so a small change can ask for a lot: it
        // gets there in a swing.
        let (asks, quick) = (hand - rest, 24.0);
        let [push, speed] = &mut self.push;
        *speed = (*speed + (asks - *push) * (quick * quick * dt)) / (1.0 + quick * dt).powi(2);
        *push += *speed * dt;
        let hand = reach(rest + *push);
        let up = (turn * (hand - from)).normalize_or(Vec3::Y);
        let hand = heel + up * (LONG * size);
        // The lower hand slides up when the blade is too far away for it.
        let shoulder = g.pos[self.one.joints.arms[self.low][1]];
        let mut grip = 0.30 + 0.14 * swing;
        while grip > 0.13 && shoulder.distance(hand - up * (grip * size)) > 0.62 * size {
            grip -= 0.01;
        }
        self.grip += (grip - self.grip) * (1.0 - (-18.0 * dt).exp());
        let lower = hand - up * (self.grip * size);
        let radius = 0.016;
        let mut room = Globals::default();
        for (k, p) in [(top, hand), (self.low, lower)] {
            let l = if k == 0 { 1.0 } else { -1.0 };
            let shoulder = g.pos[self.one.joints.arms[k][1]];
            // The forearm comes from an elbow that hangs out to the side.
            // The upper one further, or the wrist folds over the stick.
            let out = if k == top { Vec3::new(0.20 * l, -0.10, -0.10) } else { Vec3::new(0.12 * l, -0.22, -0.10) };
            let elbow = shoulder.lerp(p, 0.45) + turn * out * size;
            let pole = (elbow - shoulder.lerp(p, 0.5)).normalize_or(Vec3::NEG_Y);
            let round = if k == top { (-1.5, 2.4) } else { (0.1, 1.5) };
            let aim = self.one.grasp(dt, k, Shaft { at: p, thumb: -up, radius }, (elbow, pole), (&mut self.roll[k], round), g, &mut room);
            let free = if k == self.low { smooth(self.loose) } else { 0.0 };
            let swung = (free > 0.0).then(|| self.one.turns(k, g));
            self.one.arm_along(k, &[(aim, 1.0)], g);
            // From one end of what a forearm can turn to the other it goes
            // through the middle, in time, and the palm stays on the shaft.
            if let Some(was) = self.turns[k] {
                let mut to = self.one.turns(k, g);
                let mut late = false;
                for i in 2..4 {
                    let Some(rule) = &self.one.rules.rules[self.one.joints.arms[k][i]] else { continue };
                    let (a, b) = (rule.read(was[i]), rule.read(to[i]));
                    late |= (0..3).any(|n| (b[n] - a[n]).abs() > ROLLS * dt);
                    to[i] = rule.write(std::array::from_fn(|n| a[n] + (b[n] - a[n]).clamp(-ROLLS * dt, ROLLS * dt)));
                }
                if late {
                    self.one.turn_arm(k, to, g);
                    let hand = g.rot[self.one.joints.arms[k][3]];
                    let palm = self.one.build.palms[k].at;
                    let aim = Aim { wrist: aim.wrist + aim.turn * palm - hand * palm, turn: hand, ..aim };
                    self.one.arm_along(k, &[(aim, 1.0)], g);
                }
            }
            self.turns[k] = Some(self.one.turns(k, g));
            if let Some(swung) = swung {
                let held = self.one.turns(k, g);
                self.one.turn_arm(k, std::array::from_fn(|i| held[i].slerp(swung[i], free)), g);
            }
        }
        Stick { blade, toe, up, shots: self.shots }
    }
}

/// How far towards `to` somebody gets in `t` seconds who skates with
/// `velocity` now: they have to turn first, and pick up speed.
fn covers(velocity: Vec3, to: Vec3, t: f32) -> f32 {
    let v = velocity.dot(to.normalize_or_zero());
    let late = 0.12 + 0.35 * (1.0 - v / velocity.length().max(1.5)).clamp(0.0, 2.0);
    let t = (t - late).max(0.0);
    let v = v.max(0.0);
    let gains = ((6.4 - v) / 2.4).max(0.0).min(t);
    v * t + 1.2 * gains * gains + 2.4 * gains * (t - gains)
}

/// How fast elbow and wrist turn at most, radians a second.
const ROLLS: f32 = 14.0;
/// The upper hand stays this far from its shoulder.
const ROOM: f32 = 0.45;

impl Send {
    /// What the puck must get at `from` to end up where it is aimed, for
    /// somebody who moves.
    fn aim(&mut self, from: Vec3, moves: Vec3, flat: bool) {
        let d = self.to - from;
        let far = d.with_y(0.0).length().max(0.3);
        let way = d.with_y(0.0) / far;
        let v = self.speed;
        let takes = far / v;
        let up = if flat || self.to.y < from.y + 0.05 { 0.0 } else { d.y / takes + 0.5 * GRAVITY * takes };
        self.velocity = way * v + Vec3::Y * up;
        let own = (way * v - moves).with_y(0.0);
        (self.way, self.fast) = (own.normalize_or(way), own.length().max(3.0));
    }

    /// The blade as seen from the body, and whether the puck lies at it.
    fn blade(&self, tee: Vec3, way: Vec3, s: f32, size: f32, sweep: f32) -> (Vec3, bool) {
        let t = self.t;
        if !t.is_finite() || !tee.is_finite() {
            return (if tee.is_finite() { tee } else { Vec3::ZERO }, false);
        }
        let way = way.normalize_or(Vec3::Z);
        let size = if size.is_finite() { size.max(0.1) } else { 1.0 };
        // How far it goes back and through.
        let (behind, ahead) = (0.55 * size, 0.25 * size);
        if t >= 0.0 {
            let x = 1.0 - (-t * 13.0).exp();
            let k = if self.slap {
                1.0
            } else if self.speed.is_finite() {
                (self.speed / 18.0).clamp(0.3, 1.0)
            } else {
                0.3
            };
            let start = if self.slap { 0.0 } else { ahead };
            // Through and up, and round to the other side: a real wrist shot
            // (motion capture, 24 pictures a second) has the stick level 0.18 s
            // after the puck left it, and ends 15 degrees over that.
            let u = (t / 0.30).min(1.0);
            let up = 1.24 * k * k * u * (1.5 - 0.5 * u * u);
            let q = tee + way * (start + 0.62 * k * size * x) + Vec3::new(-s * 0.16 * k * x * x, up, 0.0) * size;
            return (q, false);
        }
        if self.slap {
            let top = tee - way * (0.95 * size) + Vec3::new(0.16 * s, 0.95, -0.10) * size;
            if t < -SLAP {
                let u = ease(((t + WIND + SLAP) / (WIND - 0.06)).clamp(0.0, 1.0));
                let q = tee.lerp(top, u) + Vec3::new(0.12 * s, 0.0, -0.06) * (size * (u * std::f32::consts::PI).sin());
                return (q, false);
            }
            // Down in a round, faster and faster.
            let u = ((t + SLAP) / SLAP).clamp(0.0, 1.0).powf(1.7);
            let q = top.lerp(tee, u) - Vec3::Y * (0.16 * size * (u * std::f32::consts::PI).sin()) + Vec3::new(0.10 * s, 0.0, 0.0) * (size * (u * std::f32::consts::PI).sin());
            return (q.with_y(q.y.max(0.004)), false);
        }
        let long = behind + ahead;
        let fast = if self.fast.is_finite() { self.fast.max(1e-3) } else { 3.0 };
        // Even push: from rest to full speed over the whole way.
        let takes = (2.0 * long / fast).max(1e-3);
        let safe_sweep = if sweep.is_finite() {
            sweep.clamp(0.0, 2.0 * BACK)
        } else {
            (1.6 / fast).clamp(0.0, 2.0 * BACK)
        };
        let progress = ((t + takes) / takes).clamp(0.0, 1.0);
        let from = if t < -takes {
            -behind
        } else {
            (-behind + long * progress * progress).clamp(-behind, ahead)
        };
        let u = smooth((t + BACK + safe_sweep) / (BACK - 0.04));
        let start = if self.from.is_finite() {
            tee + (self.from - tee).clamp_length_max(1.45 * size)
        } else {
            tee - way * behind
        };
        let q = tee + way * from.min(ahead);
        (if t < -takes { start.lerp(q, u) } else { q }, true)
    }
}

/// Ice with boards round it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rink {
    pub middle: Vec3,
    /// Half as wide and half as long, along X and Z.
    pub half: Vec2,
    pub corner: f32,
}

impl Rink {
    /// How far inside a place is, and the way in from the boards.
    #[must_use]
    pub fn inside(&self, p: Vec3) -> (f32, Vec3) {
        let d = Vec2::new(p.x - self.middle.x, p.z - self.middle.z);
        let r = self.corner;
        let q = d.abs() - (self.half - r);
        let sign = Vec2::new(d.x.signum(), d.y.signum());
        let (deep, n) = if q.x > 0.0 && q.y > 0.0 {
            (r - q.length(), -q.normalize_or(Vec2::X) * sign)
        } else if q.x > q.y {
            (r - q.x, Vec2::new(-sign.x, 0.0))
        } else {
            (r - q.y, Vec2::new(0.0, -sign.y))
        };
        (deep, Vec3::new(n.x, 0.0, n.y))
    }

    /// The puck comes back from the boards.
    pub fn keep(&self, puck: &mut Ball) -> bool {
        let (deep, n) = self.inside(puck.at);
        let over = puck.make.radius - deep;
        if over <= 0.0 {
            return false;
        }
        puck.at += n * over;
        let into = puck.velocity.dot(n);
        if into < 0.0 {
            puck.velocity -= n * (1.45 * into);
            puck.velocity *= 0.92;
        }
        into < -0.5
    }
}

/// Friends with a puck and a goal or two.
#[derive(Clone)]
pub struct Shinny {
    pub players: Vec<Skater>,
    pub now: Vec<Icing>,
    pub puck: Ball,
    pub goals: Vec<Goal>,
    pub rink: Rink,
    /// Whose puck it is.
    pub turn: usize,
    pub scored: u32,
    held: f32,
    lost: f32,
    long: f32,
    clock: f32,
    seed: u32,
    n: u32,
    plan: Want,
    /// Which of them does as they are told, and what: somebody with keys. The
    /// last strides to a puck beside them are done for them.
    pub led: Option<(usize, Want)>,
    /// How long their stick has been at the puck of somebody else, and since
    /// when they have not had it.
    reach: f32,
    without: f32,
}

impl Shinny {
    #[must_use]
    pub fn new(players: Vec<Skater>, puck: Ball, goals: Vec<Goal>, rink: Rink, seed: u32) -> Self {
        let now = vec![Icing::default(); players.len()];
        Self { players, now, puck, goals, rink, turn: 0, scored: 0, held: 0.0, lost: 0.0, long: 2.5, clock: 0.0, seed, n: 0, plan: Want::Watch, led: None, reach: 0.0, without: 0.0 }
    }

    /// One more plays, from where they stand. Their number.
    pub fn join(&mut self, who: Skater) -> usize {
        self.players.push(who);
        self.now.push(Icing::default());
        self.players.len() - 1
    }

    /// Number `i` has had enough; the ones after them move up.
    pub fn leave(&mut self, i: usize) -> Skater {
        let who = self.players.remove(i);
        self.now.remove(i);
        if self.turn == i {
            (self.turn, self.held, self.plan) = (self.nearest(self.puck.at, None), 0.0, Want::Watch);
        } else if self.turn > i {
            self.turn -= 1;
        }
        self.led = match self.led {
            Some((k, w)) if k != i => Some((k - usize::from(k > i), w)),
            _ => None,
        };
        who
    }

    /// What somebody does who is told `want`.
    fn told(&mut self, me: usize, want: Want, dt: f32) -> Want {
        let p = &self.players[me];
        let away = (self.puck.at - p.place().0).with_y(0.0);
        let goes = match want {
            Want::Skate(v) | Want::Carry(v) => v,
            _ => Vec3::ZERO,
        };
        if self.turn != me {
            return Want::Skate(goes);
        }
        if p.busy() {
            return self.plan;
        }
        if goes == Vec3::ZERO && self.netted().is_some() {
            return self.active(dt);
        }
        self.plan = Want::Watch;
        match want {
            Want::Pass(_) | Want::Shoot(_) | Want::Slap(_) if p.has() => {
                self.plan = want;
                want
            }
            _ if p.has() => Want::Carry(goes),
            _ if away.length() < 2.5 && goes.dot(away) >= 0.0 => Want::Take,
            _ => Want::Skate(goes),
        }
    }

    fn dice(&mut self) -> f32 {
        self.n += 1;
        (chance(self.seed, self.n) * 0.7 + 0.5).clamp(0.0, 0.999)
    }

    #[must_use]
    pub fn plan(&self) -> Want {
        self.plan
    }

    pub fn step(&mut self, dt: f32) -> Touch {
        self.clock += dt;
        self.steal(dt);
        let t = self.turn;
        if self.players[t].has() {
            self.held += dt;
        }
        let mut all = Touch::default();
        for i in 0..self.players.len() {
            let want = match self.led {
                Some((l, want)) if l == i => self.told(i, want, dt),
                _ if i == t => self.active(dt),
                _ => Want::Skate(self.open(i)),
            };
            let want = if i == t && self.netted().is_some() { want } else { self.clear(i, want) };
            let touch = self.players[i].step(dt, want, &mut self.puck, i == t, &self.goals, &mut self.now[i]);
            if i == t {
                all |= touch;
            }
        }
        for p in &mut self.players {
            p.stay_in(&self.rink);
        }
        self.rink.keep(&mut self.puck);
        let gone = !self.players[t].has() && !self.players[t].busy();
        self.lost = if gone { self.lost + dt } else { 0.0 };
        if self.lost > 0.5 && self.held > 0.0 {
            (self.held, self.plan) = (0.0, Want::Watch);
        }
        if all.contains(Touch::GOAL) {
            self.scored += 1;
        }
        // It is somebody else's when it left, or was lost.
        let sent = self.now[t].sent;
        if sent {
            self.plan = match self.plan {
                Want::Pass(p) => Want::Pass(p),
                _ => Want::Watch,
            };
            self.held = 0.0;
        }
        if !self.players[t].busy() && self.held == 0.0 {
            let to = match self.plan {
                Want::Pass(p) => self.nearest(p, Some(t)),
                _ => {
                    let p = self.puck.at + self.puck.velocity * 0.4;
                    let to = self.nearest(p, None);
                    let d = |i: usize| self.players[i].place().0.distance(p);
                    if d(to) + 1.0 < d(t) { to } else { t }
                }
            };
            if to != t {
                self.held = 0.0;
                self.turn = to;
            }
            self.plan = Want::Watch;
        }
        all
    }

    /// Whoever has keys and gets their stick to the puck takes it away.
    fn steal(&mut self, dt: f32) {
        let Some((me, want)) = self.led else { return };
        let t = self.turn;
        self.without = if t == me && self.players[me].has() { 0.0 } else { self.without + dt };
        let p = &self.players[me];
        let (at, yaw, velocity) = p.place();
        let to = (self.puck.at - at).with_y(0.0);
        let size = p.one.build.size;
        let ahead = to.dot(Quat::from_rotation_y(yaw) * Vec3::Z);
        let wants = want != Want::Watch && t != me && matches!(self.players[t].now, Do::Tap { .. });
        let near = to.length() < 1.45 * size && ahead > 0.35 * to.length();
        self.reach = if wants && near { self.reach + dt } else { 0.0 };
        if self.reach > 0.18 {
            // A poke, and it comes along.
            let spot = at + Quat::from_rotation_y(yaw) * p.spot();
            self.players[t].now = Do::Free;
            self.puck.velocity = velocity + (spot - self.puck.at).with_y(0.0) * 1.6;
            (self.turn, self.held, self.lost, self.plan, self.reach) = (me, 0.0, 0.0, Want::Watch, 0.0);
        }
    }

    fn nearest(&self, p: Vec3, but: Option<usize>) -> usize {
        (0..self.players.len())
            .filter(|i| Some(*i) != but)
            .min_by(|a, b| {
                let d = |i: usize| self.players[i].place().0.distance(p);
                d(*a).total_cmp(&d(*b))
            })
            .unwrap_or(0)
    }

    /// A round over the ice, each with their own phase.
    fn round(&self, i: usize, ahead: f32) -> Vec3 {
        let a = self.clock * 0.42 + ahead + i as f32 * std::f32::consts::TAU / self.players.len() as f32;
        let half = (self.rink.half - Vec2::splat(2.6)).max(Vec2::splat(1.0));
        self.rink.middle + Vec3::new(a.sin() * half.x, 0.0, (a * 1.0).cos() * half.y * 0.75)
    }

    /// Skates about, open for a pass.
    fn open(&self, i: usize) -> Vec3 {
        let (at, ..) = self.players[i].place();
        let to = (self.round(i, 0.5) - at).with_y(0.0);
        if to.length() < 0.6 { Vec3::ZERO } else { to.normalize() * (1.2 * to.length()).clamp(1.5, 5.2) }
    }

    fn active(&mut self, _dt: f32) -> Want {
        let me = self.turn;
        if self.players[me].busy() {
            return self.plan;
        }
        let (at, yaw, _) = self.players[me].place();
        let has = self.players[me].has();
        if let Some(g) = self.netted() {
            // Out of the net again: from the front, and backwards.
            let l = g.local(at);
            if has {
                return Want::Carry(g.out * 1.1);
            }
            let front = g.at + g.out * 0.5;
            if l.z < 0.15 || l.x.abs() > 0.9 {
                let round = if l.z < 0.6 { g.at + Vec3::Y.cross(g.out) * (1.9 * l.x.signum()) + g.out * 1.4 } else { front + g.out * 0.4 };
                let to = (round - at).with_y(0.0);
                return Want::Skate(to.normalize_or(g.out) * (1.6 * to.length()).clamp(1.4, 4.5));
            }
            return Want::Take;
        }
        if !has {
            return Want::Take;
        }
        if self.held < self.long {
            let to = (self.round(me, 0.9) - at).with_y(0.0);
            return Want::Carry(to.normalize_or(Vec3::Z) * (1.1 * to.length()).clamp(2.2, 5.0));
        }
        if self.plan == Want::Watch {
            self.long = 1.6 + 2.4 * self.dice();
            let ahead = Quat::from_rotation_y(yaw) * Vec3::Z;
            let seen = self.goals.iter().copied().filter(|g| {
                let l = g.local(at);
                let d = (g.at - at).with_y(0.0);
                l.z > 3.0 && l.z < 13.0 && l.x.abs() < 0.9 * l.z && d.normalize_or(ahead).dot(ahead) > 0.1
            });
            // Who has not had it for long gets it before anybody shoots.
            let longs = self.led.map(|l| l.0).filter(|l| *l != me && self.without > 5.0);
            if let Some(to) = longs {
                self.plan = Want::Pass(self.players[to].place().0);
            } else if let Some(g) = seen.min_by(|a, b| a.at.distance(at).total_cmp(&b.at.distance(at))) {
                let side = if self.dice() < 0.5 { 1.0 } else { -1.0 };
                let to = g.mouth(side * (0.45 + 0.35 * self.dice()), 0.12 + 0.62 * self.dice());
                self.plan = if self.dice() < 0.35 { Want::Slap(to) } else { Want::Shoot(to) };
            } else if self.players.len() > 1 {
                let to = (me + 1 + (self.dice() * (self.players.len() - 1) as f32) as usize) % self.players.len();
                self.plan = Want::Pass(self.players[to].place().0);
            }
        }
        if let Want::Pass(p) = self.plan {
            // To where they will be.
            let to = self.nearest(p, Some(me));
            let (q, _, v) = self.players[to].place();
            let mut there = q;
            for _ in 0..3 {
                there = q + v * (0.35 + there.distance(at) / 10.0);
            }
            self.plan = Want::Pass(there + v.normalize_or_zero() * 0.8);
        }
        self.plan
    }

    /// The goal that the puck lies in.
    fn netted(&self) -> Option<Goal> {
        self.goals.iter().copied().find(|g| {
            let l = g.local(self.puck.at);
            l.z < 0.35 && l.z > -g.deep - 0.6 && l.x.abs() < 0.5 * g.wide && self.puck.velocity.length() < 4.0
        })
    }

    /// Keeps off the others, the goals and the boards.
    fn clear(&self, i: usize, want: Want) -> Want {
        let (at, _, velocity) = self.players[i].place();
        let bend = |mut v: Vec3| {
            let soon = at + velocity * 0.5;
            for (k, p) in self.players.iter().enumerate() {
                let (q, _, w) = p.place();
                let d = (soon - q - w * 0.5).with_y(0.0);
                // Who has keys may go for the puck of another.
                let room = if self.led.is_some_and(|l| l.0 == i) && k == self.turn { 1.0 } else { 2.0 };
                if k != i && d.length() < room {
                    v += d.normalize_or(Vec3::X) * ((room - d.length()) * 3.0);
                }
            }
            for g in &self.goals {
                let d = (soon - (g.at - g.out * 0.5)).with_y(0.0);
                if d.length() < 2.6 {
                    v += d.normalize_or(g.out) * ((2.6 - d.length()) * 4.0);
                }
            }
            let (deep, n) = self.rink.inside(at + velocity * 0.7);
            if deep < 1.3 {
                v += n * ((1.3 - deep) * 4.0);
            }
            v.clamp_length_max(6.0)
        };
        match want {
            Want::Skate(v) => Want::Skate(bend(v)),
            Want::Carry(v) => Want::Carry(bend(v)),
            w => w,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    /// Safe shaft elevation pitch in degrees, guarding against `|y| > 1.0` and non-finite inputs.
    #[inline]
    fn stick_pitch_deg(up: Vec3) -> f32 {
        if up.y.is_finite() {
            up.y.clamp(-1.0, 1.0).asin().to_degrees()
        } else {
            0.0
        }
    }

    #[derive(Default, Debug)]
    struct Watch {
        was: Option<(Globals, Stick, [Edge; 2])>,
        /// Hands off the shaft, hands' speed, the blade's, sideways skates.
        off: f32,
        fast: f32,
        blade: f32,
        slip: f32,
        pain: f32,
        /// In how many frames something hurt.
        sore: usize,
        foot: f32,
        hips: f32,
        steep: [f32; 2],
        /// How far the elbow of the upper arm folds, degrees.
        elbow: f32,
    }

    impl Watch {
        fn see(&mut self, me: &Skater, now: &Icing) {
            let g = &now.body;
            let j = &me.one.joints;
            let size = me.one.build.size;
            let mut sore = 0.0f32;
            let hand = now.stick.heel() + now.stick.up * (LONG * size);
            for (k, down) in [(1 - me.low, 0.0), (me.low, me.grip * size)] {
                let w = j.arms[k][3];
                let palm = g.pos[w] + g.rot[w] * me.one.build.palms[k].at;
                let to = hand - now.stick.up * down;
                let d = (palm - to).reject_from_normalized(now.stick.up).length();
                if k != me.low || me.loose == 0.0 {
                    self.off = self.off.max(d);
                }
                for a in &j.arms[k][1..] {
                    let p = me.one.rules.pain(g, *a);
                    self.pain = self.pain.max(p);
                    sore = sore.max(p);
                }
            }
            let [_, arm, fore, wrist] = j.arms[1 - me.low];
            let open = (g.pos[arm] - g.pos[fore]).angle_between(g.pos[wrist] - g.pos[fore]);
            self.elbow = self.elbow.max(180.0 - open.to_degrees());
            let steep = stick_pitch_deg(now.stick.up);
            self.steep = [self.steep[0].min(steep), self.steep[1].max(steep)];
            self.sore += usize::from(sore > 2.0);
            let edges = me.legs.edges();
            for k in 0..2 {
                self.foot = self.foot.max(g.pos[j.legs[k][2]].distance(me.legs.sole(k).ankle));
            }
            if let Some((was, stick, old)) = &self.was {
                for k in 0..2 {
                    let w = j.arms[k][3];
                    self.fast = self.fast.max((g.pos[w].distance(was.pos[w])) / DT);
                    if old[k].on && edges[k].on && !me.legs.stops() && me.legs.velocity.length() > 0.9 {
                        let go = (edges[k].at - old[k].at).with_y(0.0) / DT;
                        self.slip = self.slip.max(go.dot(Quat::from_rotation_y(edges[k].yaw) * Vec3::X).abs());
                    }
                }
                self.blade = self.blade.max(now.stick.blade.distance(stick.blade) / DT);
                self.hips = self.hips.max(((g.pos[0] - was.pos[0]) / DT - me.legs.velocity).length());
            }
            self.was = Some((g.clone(), now.stick, edges));
        }

        fn say(&self) -> String {
            format!("elbow {:.0} off the shaft {:.3} hands {:.1} blade {:.1} slip {:.2} pain {:.2} foot {:.3} hips {:.2} shaft {:.0} to {:.0} up", self.elbow, self.off, self.fast, self.blade, self.slip, self.pain, self.foot, self.hips, self.steep[0], self.steep[1])
        }
    }

    fn puck(x: f32, z: f32) -> Ball {
        Ball::of(Make::PUCK, Vec3::new(x, Make::PUCK_HIGH, z))
    }

    /// Who races without the puck has one hand on the stick and swings the
    /// other arm through, from behind the back to before the chest.
    #[test]
    fn who_races_pumps_an_arm() {
        let mut me = Skater::new(Build::plain(1.8), Vec3::ZERO, 0.0, 1.0, 1);
        let (mut puck, mut now) = (puck(0.0, 90.0), Icing::default());
        let (mut free, mut held, mut high, mut turn) = ([9.0f32, -9.0f32], [9.0f32, -9.0f32], [9.0f32, -9.0f32], 0.0f32);
        let mut was: Option<Quat> = None;
        let (mut before, mut quick): (Option<[Quat; 3]>, f32) = (None, 0.0);
        for i in 0..60 * 8 {
            me.step(DT, Want::Skate(Vec3::Z * 8.4), &mut puck, true, &[], &mut now);
            let elbow = {
                let (g, arm) = (&now.body, me.one.joints.arms[me.low]);
                [1, 2, 3].map(|n| g.rot[arm[n]])
            };
            if let Some(w) = &before {
                let d: [f32; 3] = std::array::from_fn(|n| elbow[n].angle_between(w[n]) / DT);
                quick = quick.max(d.into_iter().fold(0.0, f32::max));
            }
            before = Some(elbow);
            if i < 60 * 5 {
                continue;
            }
            let (g, j) = (&now.body, &me.one.joints);
            let hand = |k: usize| (g.pos[j.arms[k][3]] - g.pos[j.arms[k][1]]) / me.one.build.size;
            let (a, b) = (hand(me.low), hand(1 - me.low));
            free = [free[0].min(a.z), free[1].max(a.z)];
            held = [held[0].min(b.z), held[1].max(b.z)];
            high = [high[0].min(b.y), high[1].max(b.y)];
            let q = g.rot[j.arms[me.low][1]];
            turn = turn.max(was.map_or(0.0, |w| w.angle_between(q) / DT));
            was = Some(q);
            if i % 6 == 0 && i < 60 * 6 + 12 {
                println!("free {a:.2} held {b:.2}");
            }
        }
        println!("free {free:.2?} held {held:.2?} high {high:.2?} turns {turn:.1}, letting go {quick:.1}");
        assert!(free[0] < -0.22 && free[1] > 0.15 && held[1] - held[0] > 0.05 && high[1] < -0.02 && turn < 8.0 && quick < 12.0);
    }

    #[test]
    fn the_puck_stays_at_the_stick() {
        for speed in [0.0, 2.5, 5.5] {
            let mut me = Skater::new(Build::plain(1.8), Vec3::ZERO, 0.0, 1.0, 1);
            let mut b = puck(-0.2, 1.6);
            let (mut now, mut w, mut touches, mut had) = (Icing::default(), Watch::default(), 0, 0);
            for i in 0..60 * 14 {
                let t = i as f32 * DT;
                let want = if me.has() { Want::Carry(Quat::from_rotation_y((t * 0.5).sin() * 1.8) * Vec3::Z * speed) } else { Want::Take };
                me.step(DT, want, &mut b, true, &[], &mut now);
                w.see(&me, &now);
                touches += usize::from(now.touched);
                had += usize::from(me.has());
            }
            println!("{speed}: {touches} touches, had it {:.0}%, went {:.0}; {}", had as f32 / 8.4, me.place().0.length(), w.say());
            assert!(had > 760 && touches > 15);
            assert!(w.elbow < 140.0 && w.fast < 9.0, "the arms must have room and never jump");
        }
    }

    #[test]
    fn passes_and_shots_arrive() {
        let goal = Goal::hockey(Vec3::Z * 14.0, std::f32::consts::PI);
        for (what, skill) in [("pass", 1.0), ("wrist", 0.97), ("slap", 0.97), ("wrist", 0.2)] {
            let (mut score, mut near, mut w) = (0, 0.0f32, Watch::default());
            for seed in 0..10 {
                let mut me = Skater::new(Build::plain(1.8), Vec3::new(seed as f32 * 0.6 - 3.0, 0.0, 0.0), 0.0, skill, seed);
                let mut b = puck(me.place().0.x - 0.2, 1.8);
                let mut now = Icing::default();
                w.was = None;
                let to = goal.mouth(if seed % 2 == 0 { 0.6 } else { -0.6 }, 0.5);
                let (mut sent, mut best, mut scored) = (false, f32::MAX, false);
                for i in 0..60 * 6 {
                    let want = match what {
                        _ if sent => Want::Watch,
                        _ if i < 70 && me.has() => Want::Carry(Vec3::Z * 3.0),
                        "pass" => Want::Pass(to.with_y(0.0)),
                        "slap" => Want::Slap(to),
                        _ => Want::Shoot(to),
                    };
                    let goals: &[Goal] = if what == "pass" { &[] } else { &[goal] };
                    scored |= me.step(DT, want, &mut b, true, goals, &mut now).contains(Touch::GOAL);
                    sent |= now.sent;
                    w.see(&me, &now);
                    best = best.min(b.at.with_y(0.0).distance(to.with_y(0.0)));
                }
                assert!(sent, "never sent {what} {seed}: {:?}", me.now);
                near = near.max(best);
                score += usize::from(scored);
            }
            println!("{what} at {skill}: {score} goals of 10, at most {near:.2} off; {}", w.say());
            match what {
                "pass" => assert!(near < 0.5),
                _ if skill > 0.9 => assert!(score > 7),
                _ => assert!(score < 8),
            }
        }
    }

    /// A wrist shot next to that of a captured player, filmed from the side:
    /// how steep the stick looks from there, in degrees down from level, so
    /// many seconds after the puck left. (Before that ours is faster: that
    /// player's blade made about 9 m/s.)
    #[test]
    fn a_wrist_shot_goes_like_a_real_one() {
        let mut me = Skater::new(Build::plain(1.8), Vec3::ZERO, 0.0, 1.0, 1);
        let (mut b, mut now) = (puck(0.0, 0.9), Icing::default());
        let to = Vec3::new(0.0, 0.8, 9.0);
        let (mut rows, mut left, mut under) = (Vec::new(), None, f32::MAX);
        let (mut fold, mut opens, mut held, mut spins) = (None, 0.0f32, None::<Quat>, 0.0f32);
        for i in 0..60 * 5 {
            let want = match left {
                None if i < 90 => Want::Carry(Vec3::ZERO),
                None => Want::Shoot(to),
                _ => Want::Watch,
            };
            me.step(DT, want, &mut b, true, &[], &mut now);
            if now.sent {
                left = Some(i);
            }
            if left.is_some() {
                let [top, head] = [me.one.joints.arms[1 - me.low][3], me.one.joints.neck[2]].map(|j| now.body.pos[j].y);
                under = under.min(head - top);
                let [_, arm, fore, wrist] = me.one.joints.arms[1 - me.low].map(|j| now.body.pos[j]);
                let hand = now.body.rot[me.one.joints.arms[1 - me.low][3]];
                if let Some(was) = held.replace(hand) {
                    spins = spins.max(hand.angle_between(was).to_degrees() / DT);
                }
                let now = (arm - fore).angle_between(wrist - fore).to_degrees();
                if let Some(was) = fold.replace(now) {
                    opens = opens.max((now - was).abs() / DT);
                }
            }
            rows.push(now.stick.up.y.atan2(-now.stick.up.z).to_degrees());
        }
        let left = left.expect("sent");
        println!("upper hand at least {:.2} under the head's joint, its elbow turns {opens:.0} degrees a second at most and the hand {spins:.0}", under);
        assert!(spins < 3000.0, "the hand jumps round the stick: {spins}");
        assert!(under > 0.20, "the stick is at the chin: {under}");
        for (t, film) in [(0.0, 69.0), (0.033, 47.0), (0.067, 32.0), (0.11, 17.0), (0.15, 8.0), (0.2, -12.0), (0.25, -15.0f32)] {
            let steep = rows[(left as f32 + t / DT).round() as usize];
            println!("{t} s: {steep:.0} down, the film {film}");
            assert!((steep - film).abs() < 8.0, "{t} s: {steep}, the film {film}");
        }
    }

    #[test]
    fn friends_play_shinny() {
        let all: Vec<_> = (4..8).map(shinny).collect();
        assert!(all.iter().map(|a| a.1).sum::<u32>() > 6, "{all:?}");
    }

    /// Four friends for a hundred seconds: how often it is sent, and goals.
    fn shinny(seed: u32) -> (usize, u32) {
        let rink = Rink { middle: Vec3::ZERO, half: Vec2::new(8.0, 14.0), corner: 4.0 };
        let goals = vec![Goal::hockey(Vec3::Z * 11.0, std::f32::consts::PI), Goal::hockey(Vec3::NEG_Z * 11.0, 0.0)];
        let players = (0..4).map(|i| Skater::new(Build::plain(1.65 + 0.06 * i as f32), Vec3::new(i as f32 * 2.0 - 3.0, 0.0, 0.0), 0.0, 0.8, i)).collect();
        let mut game = Shinny::new(players, puck(0.0, 3.0), goals, rink, seed);
        let mut w: Vec<Watch> = (0..4).map(|_| Watch::default()).collect();
        let (mut sent, mut turns, mut near) = (0, 0, f32::MAX);
        for i in 0..60 * 100 {
            let t = game.turn;
            game.step(DT);
            sent += usize::from(game.now[t].sent);
            turns += usize::from(game.turn != t);
            for (k, w) in w.iter_mut().enumerate() {
                w.see(&game.players[k], &game.now[k]);
                assert!(rink.inside(game.players[k].place().0).0 > 0.1, "{k} through the boards at {i}");
                for o in 0..k {
                    near = near.min(game.players[k].place().0.distance(game.players[o].place().0));
                }
            }
            assert!(rink.inside(game.puck.at).0 > -0.05);
        }
        for w in &w {
            println!("{}", w.say());
            // Nobody sees one frame.
            assert!(w.off < 0.16 && w.slip < 0.1 && w.foot < 0.08 && w.sore < 3, "{seed}: {} sore", w.sore);
        }
        println!("{sent} sent, {turns} turns, {} goals, nearest {near:.2}", game.scored);
        assert!(sent > 12 && turns > 6);
        (sent, game.scored)
    }

    /// Somebody with keys joins two friends on the ice: they get the puck,
    /// skate with it, pass, shoot and score, and the game goes on without them.
    #[test]
    fn somebody_joins_the_shinny() {
        let all: Vec<_> = (3..9).map(joined).collect();
        let sum = |k: usize| all.iter().map(|a| a[k]).sum::<usize>();
        let (mine, passes, shots) = (sum(0) as f32 * DT / all.len() as f32, sum(1), sum(2));
        println!("had it {mine:.0} s of 150, {passes} passes, {shots} shots in {} games", all.len());
        // Half a fair share at the least.
        assert!(mine > 25.0 && passes > 12 && shots > 12);
    }

    /// One game of two minutes and a half: steps with the puck, passes, shots.
    fn joined(seed: u32) -> [usize; 3] {
        let rink = Rink { middle: Vec3::ZERO, half: Vec2::new(7.0, 12.0), corner: 3.5 };
        let goals = vec![Goal::hockey(Vec3::Z * 9.4, std::f32::consts::PI), Goal::hockey(Vec3::NEG_Z * 9.4, 0.0)];
        let players = (0..2).map(|i| Skater::new(Build::plain(1.75), Vec3::new(i as f32 * 3.0 - 1.5, 0.0, 0.0), 0.0, 0.8, i)).collect();
        let mut game = Shinny::new(players, puck(0.0, 3.0), goals.clone(), rink, seed);
        let me = game.join(Skater::new(Build::plain(1.8), Vec3::new(4.0, 0.0, -4.0), 0.0, 0.9, seed + 2));
        let (mut mine, mut passes, mut shots) = (0, 0, 0);
        let mut w = Watch::default();
        for i in 0..60 * 150 {
            let (at, yaw, _) = game.players[me].place();
            let has = game.turn == me && game.players[me].has();
            mine += usize::from(has);
            let ahead = Quat::from_rotation_y(yaw) * Vec3::Z;
            let goal = goals[usize::from(ahead.z < 0.0)];
            let away = (game.puck.at - at).with_y(0.0);
            let want = match i % 420 {
                _ if !has => Want::Skate(away.clamp_length_max(1.0) * 4.5),
                k if k < 200 => Want::Carry(Quat::from_rotation_y(i as f32 * 0.004) * Vec3::Z * 3.5),
                _ if i % 840 < 420 => Want::Pass(game.players[0].place().0),
                _ if goal.local(at).z > 3.0 => Want::Shoot(goal.mouth(0.3, 0.3)),
                _ => Want::Carry((rink.middle - at).normalize_or(Vec3::Z) * 3.0),
            };
            game.led = Some((me, want));
            game.step(DT);
            w.see(&game.players[me], &game.now[me]);
            assert!(rink.inside(game.players[me].place().0).0 > 0.1, "through the boards at {i}");
            if game.now[me].sent {
                if matches!(want, Want::Pass(_)) { passes += 1 } else { shots += 1 }
            }
        }
        println!("{}; had it {:.0} s, {passes} passes, {shots} shots, {} goals", w.say(), mine as f32 * DT, game.scored);
        assert!(w.slip < 0.1 && w.foot < 0.08);
        game.leave(me);
        assert!(game.led.is_none() && game.turn < 2);
        let sent = (0..60 * 40).filter(|_| { game.step(DT); game.now.iter().any(|n| n.sent) }).count();
        assert!(sent > 2, "{sent}");
        [mine, passes, shots]
    }

    #[test]
    fn guards_stick_pitch_and_send_blade_bounds() {
        // Stick pitch must stay finite for |y| > 1.0 and non-finite vectors.
        assert_eq!(stick_pitch_deg(Vec3::new(0.0, 1.0005, 0.0)), 90.0);
        assert_eq!(stick_pitch_deg(Vec3::new(0.0, -1.25, 0.0)), -90.0);
        assert_eq!(stick_pitch_deg(Vec3::new(0.0, f32::NAN, 0.0)), 0.0);
        assert_eq!(stick_pitch_deg(Vec3::new(0.0, f32::INFINITY, 0.0)), 0.0);
        assert_eq!(stick_pitch_deg(Vec3::new(0.0, f32::NEG_INFINITY, 0.0)), 0.0);

        let tee = Vec3::new(-0.36, 0.0, 0.70);
        let size = 1.0;

        // Slap shot powf guard at exact boundary, slightly past, and NaN/Inf times.
        for t in [-SLAP, -SLAP + 1e-5, -0.05, -1e-6, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let s = Send {
                t,
                slap: true,
                to: Vec3::Z * 10.0,
                speed: 27.0,
                from: tee,
                way: Vec3::Z,
                fast: 27.0,
                velocity: Vec3::Z * 27.0,
            };
            let (blade, holds) = s.blade(tee, Vec3::Z, -1.0, size, 1.6 / 27.0);
            assert!(blade.is_finite(), "slap blade non-finite at t={t}: {blade:?}");
            assert!(!holds);
        }

        // Wrist shot sweep timing & bounded lateral travel (anti-tunneling) under wild inputs.
        let far_from = tee + Vec3::new(25.0, 0.0, -18.0);
        for (t, fast, speed, sweep, from) in [
            (-0.4, 3.0, 18.0, f32::NAN, far_from),
            (-0.4, 0.0, f32::NAN, f32::INFINITY, Vec3::splat(f32::NAN)),
            (-0.08, -5.0, f32::NEG_INFINITY, -10.0, far_from),
            (0.05, 18.0, f32::NAN, 99.0, far_from),
            (-0.02, 18.0, 18.0, 1.6 / 18.0, tee - Vec3::Z * 0.4),
        ] {
            let s = Send {
                t,
                slap: false,
                to: Vec3::Z * 10.0,
                speed,
                from,
                way: Vec3::ZERO,
                fast,
                velocity: Vec3::Z * 12.0,
            };
            let (blade, holds) = s.blade(tee, Vec3::ZERO, -1.0, size, sweep);
            assert!(blade.is_finite(), "wrist blade non-finite at t={t}: {blade:?}");
            assert_eq!(holds, t < 0.0);
            assert!(
                blade.distance(tee) <= 1.6 * size,
                "blade traveled too far from tee at t={t}: {} (dist={})",
                blade,
                blade.distance(tee)
            );
        }

        // Verify valid wrist shot sweep matches expected timing and stays strictly in [-behind, ahead].
        let wrist = Send {
            t: -0.05,
            slap: false,
            to: Vec3::Z * 10.0,
            speed: 18.0,
            from: tee - Vec3::Z * 0.55,
            way: Vec3::Z,
            fast: 18.0,
            velocity: Vec3::Z * 18.0,
        };
        let (b, holds) = wrist.blade(tee, Vec3::Z, -1.0, size, 1.6 / 18.0);
        assert!(holds && b.is_finite());
        let rel_z = b.z - tee.z;
        assert!((-0.55..=0.25).contains(&rel_z), "wrist blade out of sweep range: {rel_z}");
        // Non-finite pass target must not panic or corrupt skater state.
        let mut sk = Skater::new(Build::plain(1.8), Vec3::ZERO, 0.0, 1.0, 7);
        let mut b = puck(0.0, 1.0);
        let mut now = Icing::default();
        sk.step(DT, Want::Pass(Vec3::splat(f32::NAN)), &mut b, true, &[], &mut now);
        assert!(sk.place().0.is_finite() && b.at.is_finite());
    }
}
