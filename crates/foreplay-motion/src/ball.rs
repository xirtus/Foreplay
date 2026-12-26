// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Real balls: they fly, spin, roll, bounce off the floor, the backboard, the
//! rim and goal posts, and end in a net. Nothing here knows whether a shot
//! should go in. A [`Ball`] is a basketball unless it is [`Ball::of`] another
//! [`Make`].
//!
//! ```
//! use bevy_math::Vec3;
//! use foreplay_motion::ball::{Ball, Hoop, Touch};
//! let hoop = Hoop::new(Vec3::ZERO, 0.0);
//! let mut ball = Ball::at(hoop.rim + Vec3::Y * 0.8);
//! let mut scored = false;
//! for _ in 0..90 {
//!     scored |= ball.step(1.0 / 60.0, 0.0, Some(&hoop)).contains(Touch::NET);
//! }
//! assert!(scored);
//! ```

use bevy_math::{Quat, Vec3};

/// Metres, of a size 7 ball.
pub const RADIUS: f32 = 0.1195;
pub const GRAVITY: f32 = 9.81;
/// A leather ball keeps this much of its speed on wood: dropped from 1.8 m
/// it comes back to about 1.2 m.
pub const BOUNCE: f32 = 0.80;
const GLASS: f32 = 0.74;
const RIM: f32 = 0.56;
const RUB: f32 = 0.55;
/// Seconds of one small step.
const STEP: f32 = 1.0 / 480.0;

/// What a ball is made like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Make {
    /// Metres and kilograms.
    pub radius: f32,
    pub mass: f32,
    /// Its cross section, square metres.
    pub area: f32,
    /// How much of its speed it keeps when it bounces off the floor.
    pub bounce: f32,
    /// How much the air holds it back: 0.5 for a rough ball.
    pub drag: f32,
    /// How fast the floor slows it as it rolls, m/s², and how much more for
    /// each m/s it is fast.
    pub roll: f32,
    pub creep: f32,
    /// It slides and does not roll: a puck.
    pub slides: bool,
}

impl Make {
    pub const BASKETBALL: Self = Self { radius: RADIUS, mass: 0.62, area: 0.0449, bounce: BOUNCE, drag: 0.5, roll: 0.0, creep: 0.25, slides: false };
    /// Size 5, on short grass.
    pub const SOCCER: Self = Self { radius: 0.110, mass: 0.43, area: 0.0380, bounce: 0.64, drag: 0.22, roll: 0.65, creep: 0.07, slides: false };
    /// Two inches of suede and sand: it hardly bounces and does not roll off.
    pub const FOOTBAG: Self = Self { radius: 0.027, mass: 0.045, area: 0.00229, bounce: 0.10, drag: 0.5, roll: 5.0, creep: 0.25, slides: false };
    /// Vulcanised rubber on ice. Its middle is [`Make::PUCK_HIGH`] up when it
    /// lies flat, which is less than its radius: see [`Ball::step_among`].
    pub const PUCK: Self = Self { radius: 0.038, mass: 0.165, area: 0.00454, bounce: 0.30, drag: 0.6, roll: 0.75, creep: 0.03, slides: true };
    pub const PUCK_HIGH: f32 = 0.0127;

    /// How the air holds it back, per speed squared, and lifts it, per spin
    /// and speed: half the air's density times the cross section, over the
    /// mass.
    fn air(&self) -> (f32, f32) {
        let half = 0.5 * 1.2 * self.area;
        (half * self.drag / self.mass, half * self.radius / self.mass)
    }
}

/// What a ball touched.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Touch(u8);

impl Touch {
    pub const FLOOR: Self = Self(1);
    pub const BOARD: Self = Self(2);
    pub const RIM: Self = Self(4);
    /// Down through the ring: it counts.
    pub const NET: Self = Self(8);
    /// A post or the bar of a [`Goal`].
    pub const POST: Self = Self(16);
    /// All of it over the line, between the posts.
    pub const GOAL: Self = Self(32);

    #[must_use]
    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    #[must_use]
    pub fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    #[must_use]
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl std::ops::BitOrAssign for Touch {
    fn bitor_assign(&mut self, o: Self) {
        self.0 |= o.0;
    }
}

/// A basket by the rules: ring 3.05 m up and 45.7 cm wide, a board of 1.83 by
/// 1.07 m behind it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hoop {
    /// The middle of the ring.
    pub rim: Vec3,
    /// The way the board looks, into the court.
    pub out: Vec3,
}

impl Hoop {
    /// Middle of the bar's round.
    pub const RING: f32 = 0.2286 + Self::BAR;
    pub const BAR: f32 = 0.009;
    /// From the ring's middle to the face of the board.
    pub const BOARD: f32 = 0.381;
    pub const BOARD_HALF: [f32; 2] = [0.915, 0.535];
    /// Middle of the board over the ring.
    pub const BOARD_UP: f32 = 0.383;
    /// The free throw line from the ring's middle.
    pub const FREE_THROW: f32 = 4.19;
    const NET: f32 = 0.42;

    /// The ring's middle is above `floor`; `yaw` 0 looks along +Z.
    #[must_use]
    pub fn new(floor: Vec3, yaw: f32) -> Self {
        Self {
            rim: floor + Vec3::Y * 3.048,
            out: Quat::from_rotation_y(yaw) * Vec3::Z,
        }
    }

    /// The nearest point of what is hard, the way out of it, and how it
    /// throws a ball back.
    fn nearest(&self, p: Vec3) -> [(Vec3, Touch, f32, f32); 2] {
        let side = Vec3::Y.cross(self.out);
        // The board, 3 cm thick.
        let c = self.rim - self.out * (Self::BOARD + 0.015) + Vec3::Y * Self::BOARD_UP;
        let d = p - c;
        let on = c
            + side * d.dot(side).clamp(-Self::BOARD_HALF[0], Self::BOARD_HALF[0])
            + Vec3::Y * d.y.clamp(-Self::BOARD_HALF[1], Self::BOARD_HALF[1])
            + self.out * d.dot(self.out).clamp(-0.015, 0.015);
        let ring = self.rim + (p - self.rim).with_y(0.0).normalize_or(self.out) * Self::RING;
        [
            (on, Touch::BOARD, GLASS, 0.0),
            (ring, Touch::RIM, RIM, Self::BAR),
        ]
    }
}

/// A goal: two posts, a bar and a net.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Goal {
    /// The middle of the line, on the ground.
    pub at: Vec3,
    /// The way it looks, into the field.
    pub out: Vec3,
    /// Between the posts, under the bar, and from the line to the net.
    pub wide: f32,
    pub high: f32,
    pub deep: f32,
    /// Radius of a post.
    pub post: f32,
}

impl Goal {
    #[must_use]
    pub fn soccer(at: Vec3, yaw: f32) -> Self {
        Self { at, out: Quat::from_rotation_y(yaw) * Vec3::Z, wide: 7.32, high: 2.44, deep: 1.9, post: 0.06 }
    }

    /// A small one, for a few friends on a lawn.
    #[must_use]
    pub fn small(at: Vec3, yaw: f32) -> Self {
        Self { wide: 3.0, high: 2.0, deep: 1.0, post: 0.045, ..Self::soccer(at, yaw) }
    }

    #[must_use]
    pub fn hockey(at: Vec3, yaw: f32) -> Self {
        Self { wide: 1.83, high: 1.22, deep: 0.95, post: 0.030, ..Self::soccer(at, yaw) }
    }

    /// Left as it looks, up, out.
    #[must_use]
    pub fn local(&self, p: Vec3) -> Vec3 {
        let d = p - self.at;
        Vec3::new(d.dot(Vec3::Y.cross(self.out)), d.y, d.dot(self.out))
    }

    fn world(&self, d: Vec3) -> Vec3 {
        Vec3::Y.cross(self.out) * d.x + Vec3::Y * d.y + self.out * d.z
    }

    /// A place in its mouth: `side` -1 to 1 from post to post, `up` 0 to 1.
    #[must_use]
    pub fn mouth(&self, side: f32, up: f32) -> Vec3 {
        self.at + self.world(Vec3::new(0.5 * self.wide * side, self.high * up, 0.0))
    }

    /// Stops what flies into it: something `radius` thick that was at `was`
    /// and is at `at` now, `dt` later.
    pub fn meet(&self, was: Vec3, at: &mut Vec3, velocity: &mut Vec3, radius: f32, dt: f32) -> Touch {
        let mut touch = Touch::default();
        if at.distance_squared(self.at) > (self.wide + self.deep + 2.0).powi(2) {
            return touch;
        }
        let (a, mut p, mut v) = (self.local(was), self.local(*at), self.local(*velocity + self.at));
        let half = 0.5 * self.wide + self.post;
        let (top, thick) = (self.high + self.post, radius + self.post);
        for s in [1.0, -1.0] {
            let on = Vec3::new(half * s, p.y.clamp(0.0, top), 0.0);
            touch |= off(&mut p, &mut v, on, thick);
        }
        let on = Vec3::new(p.x.clamp(-half, half), top, 0.0);
        touch |= off(&mut p, &mut v, on, thick);
        let within = |q: Vec3, r: f32| q.x.abs() < half - r && q.y < top - r;
        if a.z > -radius && p.z <= -radius && within(p, 0.0) && v.z < 0.0 {
            touch |= Touch::GOAL;
        }
        // The net gives, and takes the speed out of it.
        if within(a, 0.0) && a.z < 0.0 && a.z > -self.deep - 0.8 {
            let past = Vec3::new((p.x.abs() - half + radius).max(0.0) * p.x.signum(), (p.y - top + radius).max(0.0), -(-self.deep - p.z + radius).max(0.0));
            let deep = past.length();
            if deep > 0.0 {
                let n = past / deep;
                let out = v.dot(n);
                // It hangs loose: hardly anything comes back.
                v -= n * ((if out > 0.0 { 34.0 } else { 6.0 } * out + 90.0 * deep) * dt);
                v *= 1.0 - 5.0 * dt;
                // At its end it holds.
                p -= n * (deep - 0.35).max(0.0);
            }
        }
        *at = self.at + self.world(p);
        *velocity = self.world(v);
        touch
    }
}

/// Off a round post at `on`.
fn off(p: &mut Vec3, v: &mut Vec3, on: Vec3, thick: f32) -> Touch {
    let d = *p - on;
    let l = d.length();
    if l >= thick || l < 1e-6 {
        return Touch::default();
    }
    let n = d / l;
    *p = on + n * thick;
    let into = v.dot(n);
    if into >= 0.0 {
        return Touch::default();
    }
    *v -= n * (1.62 * into);
    Touch::POST
}

/// A ball in the air or rolling. In a hand, the hand moves it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ball {
    pub at: Vec3,
    pub velocity: Vec3,
    /// Radians a second about each axis of the world.
    pub spin: Vec3,
    pub turn: Quat,
    pub make: Make,
}

impl Ball {
    /// Another kind of ball.
    #[must_use]
    pub fn of(make: Make, at: Vec3) -> Self {
        Self { make, ..Self::at(at) }
    }

    #[must_use]
    pub fn at(at: Vec3) -> Self {
        Self {
            at,
            velocity: Vec3::ZERO,
            spin: Vec3::ZERO,
            turn: Quat::IDENTITY,
            make: Make::BASKETBALL,
        }
    }

    /// The same on a field with goals.
    pub fn step_among(&mut self, dt: f32, floor: f32, goals: &[Goal]) -> Touch {
        let mut touch = Touch::default();
        let n = (dt / STEP).ceil().max(1.0);
        for _ in 0..n as usize {
            let was = self.at;
            touch |= self.small(dt / n, floor, None);
            for g in goals {
                touch |= g.meet(was, &mut self.at, &mut self.velocity, self.make.radius, dt / n);
            }
        }
        touch
    }

    /// Flies on for `dt` seconds over a floor at height `floor`.
    pub fn step(&mut self, dt: f32, floor: f32, hoop: Option<&Hoop>) -> Touch {
        let mut touch = Touch::default();
        let n = (dt / STEP).ceil().max(1.0);
        for _ in 0..n as usize {
            touch |= self.small(dt / n, floor, hoop);
        }
        touch
    }

    fn small(&mut self, dt: f32, floor: f32, hoop: Option<&Hoop>) -> Touch {
        let mut touch = Touch::default();
        let r = self.make.radius;
        // How high its middle lies.
        let lies = if self.make.slides { Make::PUCK_HIGH } else { r };
        let v = self.velocity;
        let was = self.at;
        let (drag, lift) = self.make.air();
        let pull = Vec3::NEG_Y * GRAVITY - v * (v.length() * drag) + self.spin.cross(v) * lift;
        self.velocity += pull * dt;
        self.at += 0.5 * (v + self.velocity) * dt;
        self.spin *= 1.0 - 0.05 * dt;
        self.turn = (Quat::from_scaled_axis(self.spin * dt) * self.turn).normalize();
        if self.at.y < floor + lies {
            self.at.y = floor + lies;
            touch |= Touch::FLOOR;
            // Slow bounces die, then it rolls.
            let rest = if self.velocity.y > -0.35 { 0.0 } else { self.make.bounce };
            self.hit(Vec3::Y, rest);
            if rest == 0.0 {
                let slow = self.velocity.length();
                let keep = (1.0 - self.make.creep * dt) * if slow > 0.0 { (1.0 - self.make.roll * dt / slow).max(0.0) } else { 1.0 };
                self.velocity *= keep;
                self.spin *= keep;
            }
        }
        let Some(h) = hoop else { return touch };
        if self.at.distance_squared(h.rim) > 9.0 {
            return touch;
        }
        for (p, what, back, bar) in h.nearest(self.at) {
            let d = self.at - p;
            let l = d.length();
            if l < r + bar && l > 1e-6 {
                let out = d / l;
                self.at = p + out * (r + bar);
                if self.velocity.dot(out) < 0.0 {
                    touch |= what;
                    self.hit(out, back);
                }
            }
        }
        let off = self.at - h.rim;
        let flat = off.with_y(0.0);
        if flat.length() < Hoop::RING && off.y < 0.0 && off.y > -Hoop::NET && self.velocity.y < 0.0
        {
            if was.y >= h.rim.y {
                touch |= Touch::NET;
            }
            // The net closes round it: it slows, and drops out below.
            let v = self.velocity;
            let keep = (-9.0 * dt).exp();
            self.velocity = Vec3::new(v.x * keep, v.y * (-1.6 * dt).exp(), v.z * keep) - flat * (30.0 * dt);
        }
        touch
    }

    /// Thrown back along `out`, with friction that trades speed for spin.
    fn hit(&mut self, out: Vec3, back: f32) {
        let r = self.make.radius;
        let into = self.velocity.dot(out).min(0.0);
        let push = -(1.0 + back) * into;
        if self.make.slides {
            // Smooth on smooth: hardly any friction, and it falls flat.
            self.velocity += out * push;
            if out.y > 0.9 {
                self.spin = self.spin.with_x(0.0).with_z(0.0);
                let ahead = (self.turn * Vec3::Z).with_y(0.0).normalize_or(Vec3::Z);
                self.turn = self.turn.slerp(Quat::from_rotation_y(ahead.x.atan2(ahead.z)), 0.02);
            }
            return;
        }
        // What slides over the surface there.
        let slip = self.velocity - out * self.velocity.dot(out) + self.spin.cross(-out * r);
        // A hollow ball: two thirds of m r².
        let grip = (slip.length() / 2.5).min(RUB * push);
        let rub = -slip.normalize_or_zero() * grip;
        self.velocity += out * push + rub;
        self.spin += (-out).cross(rub) / (r * 2.0 / 3.0);
    }

    /// Where it will be `after` seconds if nothing is in its way.
    #[must_use]
    pub fn later(mut self, after: f32, floor: f32) -> Self {
        self.step(after, floor, None);
        self
    }
}

/// How a shot leaves the hands so that it falls through the middle of the
/// ring: with some arc, and spinning backwards. `None` from right below.
#[must_use]
pub fn shot(from: Vec3, hoop: &Hoop) -> Option<(Vec3, Vec3)> {
    let to = hoop.rim - from;
    let flat = to.with_y(0.0);
    let far = flat.length();
    if far < 0.35 {
        return None;
    }
    let ahead = flat / far;
    let spin = Vec3::Y.cross(ahead) * -12.5;
    // The angle that needs the least push, and a little more for the arc.
    let angle = (45f32.to_radians() + 0.5 * to.y.atan2(far) + 0.055).min(1.4);
    let way = ahead * angle.cos() + Vec3::Y * angle.sin();
    let down = |speed: f32| {
        let mut b = Ball { velocity: way * speed, spin, ..Ball::at(from) };
        // Where it comes down through the ring's height.
        for _ in 0..1200 {
            let was = b.at;
            b.small(1.0 / 240.0, f32::MIN, None);
            if b.velocity.y < 0.0 && b.at.y < hoop.rim.y {
                let s = ((was.y - hoop.rim.y) / (was.y - b.at.y)).clamp(0.0, 1.0);
                return (was.lerp(b.at, s) - from).dot(ahead);
            }
        }
        0.0
    };
    let c = far * angle.tan() - to.y;
    let mut v = (GRAVITY * far * far / (2.0 * angle.cos().powi(2) * c.max(0.05))).sqrt();
    for _ in 0..5 {
        let (a, b) = (down(v), down(v + 0.05));
        let slope = ((b - a) / 0.05).max(0.2);
        v += ((far - a) / slope).clamp(-0.6, 0.6);
    }
    Some((way * v, spin))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dropped_ball_bounces_like_a_ball() {
        // The rule: from 1.8 m (its lowest point) to between 1.2 and 1.4 m
        // (its highest).
        let mut b = Ball::at(Vec3::Y * (1.8 + RADIUS));
        let (mut top, mut down) = (0.0f32, false);
        for _ in 0..300 {
            down |= b.step(1.0 / 240.0, 0.0, None).contains(Touch::FLOOR);
            if down {
                top = top.max(b.at.y + RADIUS);
            }
        }
        assert!((1.2..1.4).contains(&top), "{top}");
        for _ in 0..3000 {
            b.step(1.0 / 60.0, 0.0, None);
        }
        assert!(b.velocity.length() < 0.01 && (b.at.y - RADIUS).abs() < 0.002, "{b:?}");
    }

    #[test]
    fn a_good_shot_goes_in_from_anywhere() {
        let hoop = Hoop::new(Vec3::ZERO, 0.0);
        for i in 0..60 {
            let (far, side) = (1.0 + (i % 12) as f32 * 0.65, (i / 12) as f32 * 0.55 - 1.1);
            let from = Quat::from_rotation_y(side) * Vec3::Z * far + Vec3::Y * 2.3;
            let (velocity, spin) = shot(from, &hoop).unwrap();
            let mut b = Ball { velocity, spin, ..Ball::at(from) };
            let mut all = Touch::default();
            for _ in 0..180 {
                all |= b.step(1.0 / 60.0, 0.0, Some(&hoop));
            }
            assert!(all.contains(Touch::NET), "from {from} at {velocity}: {all:?}");
        }
    }

    /// Too flat, short or wide misses, and what misses comes back off
    /// something hard at a speed that a ball has.
    #[test]
    fn bad_shots_miss() {
        let hoop = Hoop::new(Vec3::ZERO, 0.0);
        let from = Vec3::new(0.3, 2.2, 5.5);
        let (v, spin) = shot(from, &hoop).unwrap();
        for (what, by, hits) in [
            ("short", v * 0.98, Touch::RIM),
            ("long", v * 1.07, Touch::BOARD),
            ("wide", Quat::from_rotation_y(0.05) * v, Touch::RIM),
        ] {
            let mut b = Ball { velocity: by, spin, ..Ball::at(from) };
            let mut all = Touch::default();
            for _ in 0..150 {
                all |= b.step(1.0 / 60.0, 0.0, Some(&hoop));
                assert!(b.velocity.length() < 11.0);
            }
            assert!(all.contains(hits), "{what}: {all:?}");
            if what != "long" {
                assert!(!all.contains(Touch::NET), "{what}: {all:?}");
            }
        }
    }

    #[test]
    fn it_does_not_go_through_the_board() {
        let hoop = Hoop::new(Vec3::ZERO, 0.0);
        for i in 0..20 {
            let from = hoop.rim + Vec3::new(i as f32 * 0.06 - 0.6, 0.45, 3.0);
            let mut b = Ball { velocity: Vec3::new(0.0, 1.0, -14.0), ..Ball::at(from) };
            for _ in 0..40 {
                b.step(1.0 / 30.0, 0.0, Some(&hoop));
                assert!(b.at.z > -Hoop::BOARD, "{}", b.at);
            }
        }
    }
}
