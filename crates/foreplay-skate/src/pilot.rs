// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Rides a line of tricks: for showcases, for skaters nobody plays, and as a
//! test that the park can be ridden. It holds the same [`SkateInput`] as a
//! player; nothing is put in place by hand.

use bevy_math::{Vec2, Vec3};
use foreplay_physics::skate_v2::{SkateGrab, SkateInput, SkateRigV2, SkateState, SkateTrick};

/// How a rail or ledge is ridden.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slide {
    FiftyFifty,
    FiveO,
    Nosegrind,
    Boardslide,
}

/// One thing to do, at or on the way to a place on the plan (`x`, `z`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Move {
    /// Roll to `to`, pushing up to `speed` (`m/s`), 0 to coast.
    Ride { to: Vec2, speed: f32 },
    /// Pop `trick` at `at`; `power` is how hard (0..1), `spin` the
    /// stick in the air (-1..1, positive to the right).
    Pop {
        at: Vec2,
        trick: SkateTrick,
        power: f32,
        spin: f32,
    },
    /// Pop at `at` onto a rail or ledge; leave it at its end, or with a trick
    /// when `out` says so (trick, spin, share of the rail).
    Grind {
        at: Vec2,
        slide: Slide,
        power: f32,
        out: Option<(SkateTrick, f32, f32)>,
    },
    /// Up the wall towards `over` and into the air.
    Air {
        over: Vec2,
        grab: Option<SkateGrab>,
        spin: f32,
    },
    /// On the back wheels to `to`.
    Manual { to: Vec2 },
    /// Turn the board across and stop.
    Stop,
}

/// Rides its moves one after another.
#[derive(Clone, Debug)]
pub struct Pilot {
    pub moves: Vec<Move>,
    /// The move it is doing.
    pub now: usize,
    flew: bool,
    on_rail: bool,
    load_s: f32,
    last: Option<Vec2>,
}

impl Pilot {
    #[must_use]
    pub fn new(moves: Vec<Move>) -> Self {
        Self {
            moves,
            now: 0,
            flew: false,
            on_rail: false,
            load_s: 0.0,
            last: None,
        }
    }

    #[must_use]
    pub fn done(&self) -> bool {
        self.now >= self.moves.len()
    }

    fn next(&mut self) {
        self.now += 1;
        self.flew = false;
        self.on_rail = false;
        self.load_s = 0.0;
        self.last = None;
    }

    /// Lean that turns the way it rolls towards `to`.
    fn steer(rig: &SkateRigV2, to: Vec2) -> f32 {
        let p = rig.board.position;
        let back = if rig.speed_along() < 0.0 { -1.0 } else { 1.0 };
        let way = rig.forward * back;
        let d = Vec3::new(to.x - p.x, 0.0, to.y - p.z);
        let d = d - rig.up * d.dot(rig.up);
        let off = rig.up.dot(way.cross(d)).atan2(way.dot(d));
        if d.length() < 0.25 {
            0.0
        } else {
            (-off * 2.2 * back).clamp(-1.0, 1.0)
        }
    }

    /// Whether `to` is reached or has gone by.
    fn passed(&mut self, rig: &SkateRigV2, to: Vec2, near: f32) -> bool {
        let d = to - Vec2::new(rig.board.position.x, rig.board.position.z);
        let start = *self.last.get_or_insert(d);
        d.length() < near || (d.dot(start) < 0.0)
    }

    /// Input for the next step of `dt` seconds.
    pub fn step(&mut self, rig: &SkateRigV2, dt: f32) -> SkateInput {
        let mut input = SkateInput::default();
        let Some(&now) = self.moves.get(self.now) else {
            return input;
        };
        let air = rig.state == SkateState::Airborne;
        let grinding = rig.state == SkateState::Grinding;
        let speed = rig.rider_vel.length();
        match now {
            Move::Ride { to, speed: want } => {
                input.left_stick.x = Self::steer(rig, to);
                input.push = !air && speed < want && rig.up.y > 0.97 && rig.since_landing_s > 0.5;
                input.pump = true;
                if self.passed(rig, to, 0.35) && !air {
                    self.next();
                }
            }
            Move::Pop {
                at,
                trick,
                power,
                spin,
            } => {
                if self.approach(rig, at, trick, power, dt, &mut input) {
                    input.left_stick.x = spin;
                }
                if self.flew && !air {
                    self.next();
                    return SkateInput::default();
                }
            }
            Move::Grind {
                at,
                slide,
                power,
                out,
            } => {
                self.approach(rig, at, SkateTrick::Ollie, power, dt, &mut input);
                if air {
                    input.powerslide = slide == Slide::Boardslide;
                    input.left_stick.y = match slide {
                        Slide::FiveO => -1.0,
                        Slide::Nosegrind => 1.0,
                        _ => 0.0,
                    };
                }
                if grinding {
                    self.on_rail = true;
                    input.left_stick.x = (-1.4 * rig.balance_meter).clamp(-1.0, 1.0);
                    if let Some((trick, spin, share)) = out {
                        let done = rig.active_rail_arc_t;
                        let done = if self.last.is_some_and(|s| s.x < 0.5) {
                            done
                        } else {
                            1.0 - done
                        };
                        if self.last.is_none() || self.last.is_some_and(|s| s.y != -7.0) {
                            self.last = Some(Vec2::new(rig.active_rail_arc_t, -7.0));
                        } else if done > share - 0.12 {
                            input.load = true;
                            if done >= share {
                                input.load = false;
                                input.pop = Some(trick);
                                input.strength = 0.25;
                                input.left_stick.x = spin;
                            }
                        }
                    }
                } else if air && self.on_rail {
                    input.left_stick = Vec2::new(out.map_or(0.0, |o| o.1), 0.0);
                    input.powerslide = false;
                } else if self.flew && !air {
                    self.next();
                    return SkateInput::default();
                }
            }
            Move::Air { over, grab, spin } => {
                input.pump = true;
                if air {
                    self.flew = true;
                    input.left_stick.x = spin;
                    let share = rig.air.map_or(0.0, |a| a.share());
                    input.grab = grab.filter(|_| (0.10..0.76).contains(&share));
                } else if self.flew {
                    self.next();
                } else {
                    // Straight at the wall; on it, just let it run.
                    input.left_stick.x = if rig.up.y > 0.8 {
                        Self::steer(rig, over)
                    } else {
                        0.0
                    };
                }
            }
            Move::Manual { to } => {
                input.left_stick.x = 0.5 * Self::steer(rig, to);
                let lean = rig.balance_meter;
                input.right_stick.y = (-0.36 - 0.75 * lean).clamp(-0.6, -0.13);
                if !matches!(rig.state, SkateState::Manual) {
                    input.right_stick.y = -0.36;
                }
                if self.passed(rig, to, 0.2) {
                    self.next();
                }
            }
            Move::Stop => {
                input.powerslide = speed > 0.9;
                input.left_stick.x = 0.05;
                if speed < 0.3 {
                    self.next();
                }
            }
        }
        input
    }

    /// Rolls to `at`, crouches in time and pops there. True once in the air.
    fn approach(
        &mut self,
        rig: &SkateRigV2,
        at: Vec2,
        trick: SkateTrick,
        power: f32,
        dt: f32,
        input: &mut SkateInput,
    ) -> bool {
        match rig.state {
            SkateState::Airborne => {
                self.flew |= self.load_s > 0.0;
                return self.flew;
            }
            SkateState::Grinding => return false,
            _ if self.flew => return false,
            _ => {}
        }
        let p = Vec2::new(rig.board.position.x, rig.board.position.z);
        // A small hop off a short crouch, a big one off a long one.
        let crouch = 0.24 + 0.14 * power;
        let left = at.distance(p) / rig.rider_vel.length().max(0.5);
        if left > 0.25 && self.load_s == 0.0 {
            input.left_stick.x = Self::steer(rig, at);
        }
        if left <= crouch || self.load_s > 0.0 {
            self.load_s += dt;
            input.load = true;
            input.left_stick.x = 0.0;
            if self.passed(rig, at, 0.04) {
                input.load = false;
                input.pop = Some(trick);
                input.strength = power.max(0.01);
            }
        }
        false
    }
}
