// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A real basketball: it flies, spins, bounces off the floor, the backboard
//! and the rim, and drops through the net. Nothing here knows whether a shot
//! should go in.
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
const MASS: f32 = 0.62;
pub const GRAVITY: f32 = 9.81;
/// A leather ball keeps this much of its speed on wood: dropped from 1.8 m
/// it comes back to about 1.2 m.
pub const BOUNCE: f32 = 0.80;
const GLASS: f32 = 0.74;
const RIM: f32 = 0.56;
const RUB: f32 = 0.55;
/// Half the air's density times the ball's cross section times its drag,
/// over its mass.
const DRAG: f32 = 0.5 * 1.2 * 0.0449 * 0.5 / MASS;
/// Lift of a spinning ball, per spin and speed.
const LIFT: f32 = 0.5 * 1.2 * 0.0449 * RADIUS / MASS;
/// Seconds of one small step.
const STEP: f32 = 1.0 / 480.0;

/// What a ball touched.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Touch(u8);

impl Touch {
    pub const FLOOR: Self = Self(1);
    pub const BOARD: Self = Self(2);
    pub const RIM: Self = Self(4);
    /// Down through the ring: it counts.
    pub const NET: Self = Self(8);

    #[must_use]
    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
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

/// A ball in the air or rolling. In a hand, the hand moves it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ball {
    pub at: Vec3,
    pub velocity: Vec3,
    /// Radians a second about each axis of the world.
    pub spin: Vec3,
    pub turn: Quat,
}

impl Ball {
    #[must_use]
    pub fn at(at: Vec3) -> Self {
        Self {
            at,
            velocity: Vec3::ZERO,
            spin: Vec3::ZERO,
            turn: Quat::IDENTITY,
        }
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
        let v = self.velocity;
        let was = self.at;
        let pull = Vec3::NEG_Y * GRAVITY - v * (v.length() * DRAG) + self.spin.cross(v) * LIFT;
        self.velocity += pull * dt;
        self.at += 0.5 * (v + self.velocity) * dt;
        self.spin *= 1.0 - 0.05 * dt;
        self.turn = (Quat::from_scaled_axis(self.spin * dt) * self.turn).normalize();
        if self.at.y < floor + RADIUS {
            self.at.y = floor + RADIUS;
            touch |= Touch::FLOOR;
            // Slow bounces die, then it rolls.
            let rest = if self.velocity.y > -0.35 { 0.0 } else { BOUNCE };
            self.hit(Vec3::Y, rest);
            if rest == 0.0 {
                self.velocity *= 1.0 - 0.25 * dt;
                self.spin *= 1.0 - 0.25 * dt;
            }
        }
        let Some(h) = hoop else { return touch };
        if self.at.distance_squared(h.rim) > 9.0 {
            return touch;
        }
        for (p, what, back, bar) in h.nearest(self.at) {
            let d = self.at - p;
            let l = d.length();
            if l < RADIUS + bar && l > 1e-6 {
                let out = d / l;
                self.at = p + out * (RADIUS + bar);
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
        let into = self.velocity.dot(out).min(0.0);
        let push = -(1.0 + back) * into;
        // What slides over the surface there.
        let slip = self.velocity - out * self.velocity.dot(out) + self.spin.cross(-out * RADIUS);
        // A hollow ball: two thirds of m r².
        let grip = (slip.length() / 2.5).min(RUB * push);
        let rub = -slip.normalize_or_zero() * grip;
        self.velocity += out * push + rub;
        self.spin += (-out).cross(rub) / (RADIUS * 2.0 / 3.0);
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
