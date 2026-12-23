// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Skating on real terrain: bowls, quarter pipes, banks, hips and kickers given
//! as one height function ([`SkateField`]).
//!
//! The wheels hold the board to its own forward line, so speed is one number
//! along the nose and carving costs nothing. The board leaves the ground when
//! the ground falls away faster than it can fall. In the air the rig always
//! knows where it will come down ([`AirPlan`]): the deck turns to meet that
//! slope, and a spin is stretched or slowed a little so that it ends lined up
//! with the way the board will roll.

use super::{
    BailReason, DECK_RIDE_HEIGHT, FootStance, GRAVITY_MPS2, RIDER_COM_HEIGHT, RecognizedFlick,
    SkateEnvironment, SkateInput, SkateRigV2, SkateState, SkateStepEvents, SkateTrick,
    SurfaceSample, wrap_angle_rad,
};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::sync::Arc;

/// From the middle of the deck to the front of the wheels (`m`).
const NOSE_REACH: f32 = 0.25;

type Height = dyn Fn(f32, f32) -> f32 + Send + Sync;

/// A riding surface: height (`m`) at every `(x, z)`. Slopes up to about 80° work;
/// upright faces are walls the board bumps into.
#[derive(Clone)]
pub struct SkateField(Arc<Height>);

impl std::fmt::Debug for SkateField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SkateField")
    }
}

impl PartialEq for SkateField {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// The ground under a deck.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldContact {
    pub point: Vec3,
    pub normal: Vec3,
    /// How far the deck is above riding height, along the normal (`m`).
    pub gap: f32,
}

impl SkateField {
    pub fn new(height: impl Fn(f32, f32) -> f32 + Send + Sync + 'static) -> Self {
        Self(Arc::new(height))
    }

    #[must_use]
    pub fn height(&self, x: f32, z: f32) -> f32 {
        (self.0)(x, z)
    }

    /// Upward normal over a wheel's footprint. Beside an upright edge the
    /// gentler side counts, so the edge does not tilt the ground next to it.
    #[must_use]
    pub fn normal(&self, x: f32, z: f32) -> Vec3 {
        const E: f32 = 0.012;
        const CLIFF: f32 = 8.0;
        let h = self.height(x, z);
        let slope = |ahead: f32, behind: f32| {
            let (a, b) = ((ahead - h) / E, (h - behind) / E);
            match (a.abs() > CLIFF, b.abs() > CLIFF) {
                (true, false) => b,
                (false, true) => a,
                _ => (a + b) * 0.5,
            }
        };
        let dx = slope(self.height(x + E, z), self.height(x - E, z));
        let dz = slope(self.height(x, z + E), self.height(x, z - E));
        Vec3::new(-dx, 1.0, -dz).normalize()
    }

    /// The surface under a deck whose middle is at `deck`.
    #[must_use]
    pub fn contact(&self, deck: Vec3) -> FieldContact {
        let mut n = self.normal(deck.x, deck.z);
        let mut at = deck;
        for _ in 0..4 {
            at = deck - n * DECK_RIDE_HEIGHT;
            n = self.normal(at.x, at.z);
        }
        let point = Vec3::new(at.x, self.height(at.x, at.z), at.z);
        FieldContact {
            point,
            normal: n,
            gap: (deck - point).dot(n) - DECK_RIDE_HEIGHT,
        }
    }

    /// Bend of the surface along `dir` (`1/m`), positive in a bowl.
    #[must_use]
    pub fn curvature(&self, at: Vec3, dir: Vec3) -> f32 {
        const E: f32 = 0.12;
        let d = Vec2::new(dir.x, dir.z).normalize_or_zero() * E;
        let h = |k: f32| self.height(at.x + d.x * k, at.z + d.y * k);
        let slope = (h(1.0) - h(-1.0)) / (2.0 * E);
        (h(1.0) + h(-1.0) - 2.0 * h(0.0)) / (E * E) / (1.0 + slope * slope).powf(1.5)
    }

    pub(super) fn surface(&self, pos: Vec3) -> SurfaceSample {
        let normal = self.normal(pos.x, pos.z);
        SurfaceSample {
            height_y: self.height(pos.x, pos.z),
            normal,
            curvature: 0.0,
            slope_angle_rad: normal.y.clamp(-1.0, 1.0).acos(),
            near_coping: false,
            is_spine_face: false,
            run_dir: -Vec3::new(normal.x, 0.0, normal.z).normalize_or_zero(),
        }
    }
}

/// How the hand holds the board.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SkateGrab {
    /// Back hand, toe side, between the feet.
    Indy,
    /// Front hand, heel side, between the feet.
    Melon,
    /// Front hand, toe side.
    Mute,
    /// Back hand, heel side, behind the back leg.
    Stalefish,
    /// Front hand on the nose.
    Nose,
    /// Back hand on the tail.
    Tail,
}

/// What a trick does to the board.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrickSpec {
    /// Full turns about the long axis; positive is a kickflip for a regular rider.
    pub flips: f32,
    /// Turns about the deck's normal, `0.5` for a shove-it.
    pub shuvs: f32,
    /// The tail (`+1`) or the nose (`-1`) hits the ground, `0` for no pop.
    pub pop: f32,
}

/// The board's part of each trick.
#[must_use]
pub fn trick_spec(trick: SkateTrick) -> TrickSpec {
    let (flips, shuvs, pop) = match trick {
        SkateTrick::Kickflip => (1.0, 0.0, 1.0),
        SkateTrick::Heelflip => (-1.0, 0.0, 1.0),
        SkateTrick::PopShuvit => (0.0, 0.5, 1.0),
        SkateTrick::VarialKickflip => (1.0, 0.5, 1.0),
        SkateTrick::Treflip => (1.0, 1.0, 1.0),
        SkateTrick::Ollie => (0.0, 0.0, 1.0),
        SkateTrick::Nollie => (0.0, 0.0, -1.0),
        _ => (0.0, 0.0, 0.0),
    };
    TrickSpec { flips, shuvs, pop }
}

/// Seconds between the tail's snap and the front foot's flick.
const FLICK_S: f32 = 0.085;

/// One flight, from leaving the ground to where it will end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AirPlan {
    pub spec: TrickSpec,
    /// Time in the air so far and in all, as far as the rig can tell (`s`).
    pub t: f32,
    pub total: f32,
    /// How long the flip takes (`s`).
    pub flip_s: f32,
    /// Which way the deck faced at take-off and will face at landing.
    pub up_from: Vec3,
    pub up_to: Vec3,
    /// Which way it will roll there (unit, along the slope).
    pub roll_to: Vec3,
    /// Turned about the rider's axis so far, and the speed of it (`rad`).
    pub turned: f32,
    pub turn_rate: f32,
    /// Take-off was up a steep transition.
    pub vert: bool,
}

impl AirPlan {
    /// Share of the flight that is over.
    #[must_use]
    pub fn share(&self) -> f32 {
        (self.t / self.total.max(0.05)).clamp(0.0, 1.0)
    }

    /// When the feet meet the board again after a flip (`s` into the flight).
    #[must_use]
    pub fn catch_s(&self) -> f32 {
        FLICK_S + self.flip_s
    }

    /// The flip and shove-it from start (`0`) to catch (`1`).
    #[must_use]
    pub fn flip_share(&self) -> f32 {
        ((self.t - FLICK_S) / self.flip_s).clamp(0.0, 1.0)
    }
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// `v` without its part along `n`, as a unit vector.
fn along(v: Vec3, n: Vec3) -> Option<Vec3> {
    (v - n * v.dot(n)).try_normalize()
}

/// Angle that turns `from` onto `to` about `axis`.
fn angle_about(axis: Vec3, from: Vec3, to: Vec3) -> f32 {
    axis.dot(from.cross(to)).atan2(from.dot(to))
}

impl SkateRigV2 {
    /// The board as it should be drawn: its middle and turn. Snapping onto a rail, a
    /// revert or a catch changes the simulated pose at once; here the change
    /// takes a tenth of a second.
    #[must_use]
    pub fn board_look(&self) -> (Vec3, Quat) {
        (
            self.board.position + self.settle_p,
            (self.settle_q * self.board_way()).normalize(),
        )
    }

    /// The board's turn, nose and tail told apart.
    fn board_way(&self) -> Quat {
        let half = if self.turned_round { PI } else { 0.0 };
        self.board.orientation * Quat::from_rotation_y(half)
    }

    /// Keeps [`Self::board_look`] continuous over this step's jumps.
    pub(super) fn settle(&mut self, dt: f32, before: (Vec3, Quat)) {
        let keep = (-dt * std::f32::consts::LN_2 / 0.045).exp();
        // What the board did beyond moving on at its own speed.
        let moved = before.0 + self.board.linear_velocity * dt - self.board.position;
        // A half-turn trick lands with the nose where the tail was: the rig
        // starts again from straight, the board stays as it lies.
        if (before.1 * Vec3::Z).dot(self.board_way() * Vec3::Z) < -0.7
            && (before.1 * Vec3::Y).dot(self.board_way() * Vec3::Y) > 0.5
        {
            self.turned_round = !self.turned_round;
        }
        let turned = (before.1 * self.board_way().inverse()).normalize();
        let turned = if turned.w < 0.0 { -turned } else { turned };
        let bailed = self.state == SkateState::Bailed;
        self.settle_p = if moved.length() > 1.0 || bailed {
            Vec3::ZERO
        } else {
            moved * keep
        };
        // Flips are meant to be fast; only a jump beyond any spin is a jump.
        let jump = turned.to_axis_angle().1 > self.settle_q.to_axis_angle().1.abs() + 0.35;
        let left = if jump { turned } else { self.settle_q };
        self.settle_q = if bailed {
            Quat::IDENTITY
        } else {
            Quat::IDENTITY.slerp(left, keep)
        };
        self.since_landing_s += dt;
    }

    /// The trick of [`SkateInput::pop`], as strong as the crouch was long.
    pub(super) fn button_pop(&mut self, dt: f32, input: &SkateInput) -> Option<RecognizedFlick> {
        let loaded = self.load_s;
        if let Some(trick) = input.pop
            && !matches!(self.state, SkateState::Airborne | SkateState::Bailed)
        {
            self.load_s = 0.0;
            return Some(RecognizedFlick {
                trick,
                load_duration_s: loaded,
                pop_strength: if input.strength > 0.0 {
                    input.strength
                } else {
                    loaded / 0.4
                }
                .clamp(0.0, 1.0),
                flick_vector: Vec2::Y,
            });
        }
        self.load_s = if input.load { loaded + dt } else { 0.0 };
        None
    }

    /// Turns the rider's frame so that `up` is `n`, by the shortest way.
    fn face(&mut self, n: Vec3) {
        let turn = Quat::from_rotation_arc(self.up, n);
        self.forward = along(turn * self.forward, n)
            .or_else(|| along(Vec3::Z, n))
            .unwrap_or(Vec3::X);
        self.up = n;
        let flat = Vec2::new(self.forward.x, self.forward.z);
        if flat.length_squared() > 1e-6 {
            self.rider_yaw = flat.x.atan2(flat.y);
        }
    }

    fn turn(&mut self, angle: f32) {
        self.forward = Quat::from_axis_angle(self.up, angle) * self.forward;
        self.face(self.up);
    }

    /// Deck from the rider's frame and the board's own angles.
    fn pose_board(&mut self, roll: f32) {
        let left = self.up.cross(self.forward);
        let frame = Quat::from_mat3(&bevy_math::Mat3::from_cols(left, self.up, self.forward));
        let b = &mut self.board;
        b.orientation = (frame
            * Quat::from_rotation_y(b.shuv_angle + self.slide_yaw)
            * Quat::from_rotation_x(-b.pitch_angle)
            * Quat::from_rotation_z(b.flip_angle + roll))
        .normalize();
    }

    /// Signed speed along the nose.
    #[must_use]
    pub fn speed_along(&self) -> f32 {
        self.rider_vel.dot(self.forward)
    }

    pub(super) fn step_field_ground(
        &mut self,
        dt: f32,
        input: &SkateInput,
        env: &SkateEnvironment,
        recognized: Option<RecognizedFlick>,
        events: &mut SkateStepEvents,
    ) {
        let Some(field) = env.field.as_ref() else {
            return;
        };
        self.air = None;
        self.grab = None;
        self.grab_reach = (self.grab_reach - dt * 7.0).max(0.0);
        let here = field.contact(self.board.position);
        self.face(here.normal);
        self.surface_normal = here.normal;
        let n = here.normal;

        if input.revert && self.revert_cooldown == 0 && self.rider_vel.length() > 1.2 {
            self.turn(PI);
            self.stance = self.stance.after_revert();
            self.revert_cooldown = 36;
            self.rider_vel *= 0.92;
            self.last_landed_trick = Some(SkateTrick::Revert);
            self.trick_history.push(SkateTrick::Revert);
            events.triggered_trick = Some(SkateTrick::Revert);
            events.landed_trick = Some(SkateTrick::Revert);
        }
        if let Some(flick) = recognized {
            let speed = self.config.min_pop_velocity
                + (self.config.max_pop_velocity - self.config.min_pop_velocity)
                    * flick.pop_strength;
            self.rider_vel += (Vec3::Y + n).normalize() * speed;
            self.leave_ground(field, Some(flick.trick), input, events);
            return;
        }

        // Manuals: hold the balance with the right stick, the same as on the flat.
        let stick = input.right_stick;
        let mut speed = self.speed_along();
        let was_manual = matches!(self.state, SkateState::Manual | SkateState::NoseManual);
        let wants = if self.flick_buffer.is_loading() || stick.x.abs() > 0.3 || speed.abs() < 1.0 {
            None
        } else if (-0.6..=-0.12).contains(&stick.y) && (was_manual || stick.y <= -0.22) {
            Some(SkateTrick::Manual)
        } else if (0.12..=0.6).contains(&stick.y) && (was_manual || stick.y >= 0.22) {
            Some(SkateTrick::NoseManual)
        } else {
            None
        };
        if let Some(trick) = wants {
            if !was_manual {
                self.balance_meter = 0.0;
                self.active_trick = Some(trick);
                events.triggered_trick = Some(trick);
            }
            self.state = if trick == SkateTrick::Manual {
                SkateState::Manual
            } else {
                SkateState::NoseManual
            };
            let ideal = if trick == SkateTrick::Manual {
                -0.36
            } else {
                0.36
            };
            self.balance_meter += (self.balance_meter * 1.45 + (stick.y - ideal) * 3.8) * dt;
        }
        if was_manual && (wants.is_none() || self.balance_meter.abs() > 1.0) {
            if let Some(trick) = self.active_trick.take()
                && self.balance_meter.abs() <= 1.0
            {
                self.last_landed_trick = Some(trick);
                self.trick_history.push(trick);
                events.landed_trick = Some(trick);
            }
            self.balance_meter = 0.0;
            self.state = SkateState::Rolling;
        }
        let manual = matches!(self.state, SkateState::Manual | SkateState::NoseManual);
        let tilt = match self.state {
            SkateState::Manual => 0.24 + self.balance_meter * 0.10,
            SkateState::NoseManual => -0.24 + self.balance_meter * 0.10,
            _ => 0.0,
        };
        self.board.pitch_angle += (tilt - self.board.pitch_angle) * (dt * 14.0).min(1.0);

        // Trucks: leaning right turns the way right, rolling either way.
        let lean = input.left_stick.x.clamp(-1.0, 1.0);
        let grip = if manual { 0.55 } else { 1.0 };
        self.turn(-lean * self.config.carve_turn_rate * grip * (speed / 3.0).clamp(-1.0, 1.0) * dt);

        // Powerslide: the board swings across and the wheels scrub.
        let across = if input.powerslide && speed.abs() > 0.8 {
            FRAC_PI_2 * 0.92 * if lean < 0.0 { 1.0 } else { -1.0 }
        } else {
            0.0
        };
        self.slide_yaw += (across - self.slide_yaw) * (dt * 11.0).min(1.0);
        let scrub = self.slip.powerslide_drag * self.slide_yaw.sin().powi(2);
        self.slip.is_sliding = self.slide_yaw.abs() > 0.4;
        self.slip.current_slip_ratio = (self.slide_yaw.abs() / FRAC_PI_2).min(1.0);

        // Pushing: the foot is on the ground for a third of the stride.
        if input.push && !manual && self.slide_yaw.abs() < 0.2 {
            self.push_phase = (self.push_phase + dt / 0.95).max(1e-3).fract();
            if (0.34..0.62).contains(&self.push_phase) && speed.abs() < self.config.max_roll_speed {
                speed += self.config.push_accel * dt * if speed < -0.3 { -1.0 } else { 1.0 };
            }
        } else if self.push_phase > 0.0 {
            // Finish the stride that has begun.
            self.push_phase += dt / 0.95;
            if self.push_phase >= 1.0 {
                self.push_phase = 0.0;
            }
        }

        // Slope, pump, rolling loss.
        speed += Vec3::new(0.0, -GRAVITY_MPS2, 0.0).dot(self.forward) * dt;
        let bend = field.curvature(here.point, self.forward);
        if input.pump && bend > 0.08 && speed.abs() > 1.0 && !manual {
            self.state = SkateState::Pumping;
            speed +=
                self.config.pump_gain * bend.min(0.8) * speed.abs().min(12.0) * dt * speed.signum();
        } else if !manual {
            self.state = SkateState::Rolling;
        }
        speed *= (-self.config.rolling_drag * dt).exp();
        speed -= speed.signum() * (scrub * dt).min(speed.abs());

        // On along the surface, or off it.
        self.rider_vel = self.forward * speed;
        let from = self.board.position;
        let free = |t: f32| from + self.rider_vel * t + Vec3::NEG_Y * (0.5 * GRAVITY_MPS2 * t * t);
        if field.contact(free(dt)).gap > 4e-4 && field.contact(free(0.08)).gap > 0.05 {
            self.leave_ground(field, None, input, events);
            return;
        }
        let next = from + self.rider_vel * dt;
        let mut there = field.contact(next);
        // The front wheels meet an edge before the middle of the deck does.
        let on = self.forward * speed.signum();
        let hits = self.up.y > 0.9 && !manual && {
            let q = next + on * NOSE_REACH;
            let edge = field.height(q.x + on.x * 0.05, q.z + on.z * 0.05);
            let step = self.config.step_up;
            edge - field.height(q.x, q.z) > step && edge - (q.y - DECK_RIDE_HEIGHT) > step
        };
        if hits || there.gap < -self.config.step_up {
            // An upright face: a curb, the side of a ledge, a wall.
            self.rider_vel = -self.rider_vel * 0.15;
            if speed.abs() > 3.0 {
                self.trigger_bail(BailReason::WallImpact, 1.0, events);
            }
            return;
        }
        let mut deck = next - there.normal * there.gap;
        there = field.contact(deck);
        deck -= there.normal * there.gap;
        self.board.position = deck;
        self.face(there.normal);
        self.surface_normal = there.normal;
        self.rider_vel = self.forward * speed;

        let b = &mut self.board;
        b.linear_velocity = self.rider_vel;
        b.front_wheels_grounded = self.state != SkateState::Manual;
        b.back_wheels_grounded = self.state != SkateState::NoseManual;
        b.board_caught = true;
        b.flip_angle = 0.0;
        b.shuv_angle = 0.0;
        // Standing on one truck lifts the middle of the deck.
        self.pose_board(-lean * 0.16);
        self.rider_pos = self.board.position + self.up * (RIDER_COM_HEIGHT - self.crouch_depth);
    }

    /// Where the board comes down if nothing is in the way: seconds, slope, way it rolls.
    fn landing(&self, field: &SkateField) -> (f32, Vec3, Vec3) {
        const DT: f32 = 1.0 / 60.0;
        let (mut p, mut v, mut t) = (self.board.position, self.rider_vel, 0.0);
        loop {
            v.y -= GRAVITY_MPS2 * DT;
            p += v * DT;
            t += DT;
            let c = field.contact(p);
            if (c.gap < 0.0 && v.dot(c.normal) < 0.0) || t > 4.0 {
                return (t, c.normal, along(v, c.normal).unwrap_or(self.forward));
            }
        }
    }

    fn leave_ground(
        &mut self,
        field: &SkateField,
        trick: Option<SkateTrick>,
        input: &SkateInput,
        events: &mut SkateStepEvents,
    ) {
        let n = self.surface_normal;
        let v = self.rider_vel;
        // Up a steep wall: the rider pulls in, so the board comes back down it.
        let vert = n.y < 0.64 && v.y > 1.0;
        if vert && !input.transfer {
            let inward = Vec3::new(n.x, 0.0, n.z).normalize_or_zero();
            let air_s = 2.0 * v.y / GRAVITY_MPS2;
            self.rider_vel += inward * (0.14 / air_s.max(0.2) - v.dot(inward));
        }
        self.state = SkateState::Airborne;
        self.balance_meter = 0.0;
        self.active_trick = trick.or(vert.then_some(SkateTrick::Air));
        if self.active_trick.is_some() {
            events.triggered_trick = self.active_trick;
        }
        self.air_time_s = 0.0;
        self.air_peak_y = self.board.position.y;
        self.push_phase = 0.0;
        self.plan_air(field, vert);
    }

    fn plan_air(&mut self, field: &SkateField, vert: bool) {
        let (total, up_to, roll_to) = self.landing(field);
        let spec = self.active_trick.map_or(
            TrickSpec {
                flips: 0.0,
                shuvs: 0.0,
                pop: 0.0,
            },
            trick_spec,
        );
        let spins = spec.flips != 0.0 || spec.shuvs != 0.0;
        self.board.board_caught = !spins;
        self.board.front_wheels_grounded = false;
        self.board.back_wheels_grounded = false;
        self.board.flip_angle = 0.0;
        self.board.shuv_angle = 0.0;
        self.air = Some(AirPlan {
            spec,
            t: 0.0,
            total,
            // Caught a little after the top, never slower than a real flip.
            flip_s: (total * 0.52).clamp(0.26, 0.46),
            up_from: self.up,
            up_to,
            roll_to,
            turned: 0.0,
            turn_rate: 0.0,
            vert,
        });
    }

    pub(super) fn step_field_air(
        &mut self,
        dt: f32,
        input: &SkateInput,
        env: &SkateEnvironment,
        events: &mut SkateStepEvents,
    ) {
        let Some(field) = env.field.as_ref() else {
            return;
        };
        if self.air.is_none() {
            // Off a rail or a wall.
            self.plan_air(field, false);
        }
        self.air_time_s += dt;
        self.rider_vel.y -= GRAVITY_MPS2 * dt;
        self.board.position += self.rider_vel * dt;
        self.board.linear_velocity = self.rider_vel;
        self.air_peak_y = self.air_peak_y.max(self.board.position.y);
        let Some(mut air) = self.air else { return };
        air.t += dt;
        if self.tick.is_multiple_of(4) {
            let (left, up_to, roll_to) = self.landing(field);
            air.total = air.t + left;
            air.up_to = up_to;
            air.roll_to = roll_to;
        }
        let left = (air.total - air.t).max(dt);

        // The deck turns to meet the slope it will land on.
        let s = smooth(air.share());
        let turn = Quat::from_rotation_arc(air.up_from, air.up_to);
        let up = Quat::IDENTITY.slerp(turn, s) * air.up_from;
        // At the top of a big air the body comes a little upright.
        let lift = if air.vert {
            0.22 * (PI * air.share()).sin()
        } else {
            0.0
        };
        self.face(up.lerp(Vec3::Y, lift).normalize());

        // Spin: as fast as asked, ending lined up with the way it will roll.
        let ask = -input.left_stick.x.clamp(-1.0, 1.0) * self.config.air_spin_rate;
        let to_land = Quat::from_rotation_arc(self.up, air.up_to);
        let nose = along(to_land * self.forward, air.up_to).unwrap_or(self.forward);
        let off = angle_about(air.up_to, nose, air.roll_to);
        let target = off + ((ask * left - off) / PI).round() * PI;
        // Late in the air there is no time left for another half turn.
        let rate = (target / left).clamp(-9.0, 9.0);
        air.turn_rate += (rate - air.turn_rate) * (dt / 0.05).min(1.0);
        if left < 0.12 {
            air.turn_rate = rate;
        }
        air.turned += air.turn_rate * dt;
        self.turn(air.turn_rate * dt);

        // The board's own turns.
        let sign = self.stance.lateral_sign();
        let share = air.flip_share();
        // Fast off the foot, slowing into the catch.
        let eased = 0.55 * share + 0.45 * smooth(share);
        self.board.flip_angle = sign * TAU * air.spec.flips * eased;
        self.board.shuv_angle = sign * TAU * air.spec.shuvs * eased;
        let was_caught = self.board.board_caught;
        self.board.board_caught = share >= 1.0 || (air.spec.flips == 0.0 && air.spec.shuvs == 0.0);
        events.caught_board |= self.board.board_caught && !was_caught;
        // Snap of the tail, then level by the top.
        let snap = (air.t / 0.075).min(1.0) * (1.0 - smooth((air.t - 0.075) / (air.total * 0.42)));
        self.board.pitch_angle = air.spec.pop * 0.68 * snap;

        // Across for a boardslide.
        let across = if input.powerslide {
            // Toes down the rail unless the stick says otherwise.
            let side = -input.left_stick.x;
            FRAC_PI_2
                * if side.abs() < 0.2 {
                    self.stance.lateral_sign()
                } else {
                    side.signum()
                }
        } else {
            0.0
        };
        // Off the feet slowly, quickest over the rail.
        self.slide_yaw += (across - self.slide_yaw) * (dt * (2.0 + 26.0 * air.t).min(9.0)).min(1.0);

        // A hand on the board, let go in time to land.
        if input.grab.is_some() && self.board.board_caught && left > 0.16 {
            self.grab = input.grab;
            self.grab_reach = (self.grab_reach + dt * 5.5).min(1.0);
        } else {
            self.grab_reach = (self.grab_reach - dt * 7.0).max(0.0);
            if self.grab_reach == 0.0 {
                self.grab = None;
            }
        }
        self.air = Some(air);
        self.pose_board(0.0);
        self.rider_pos = self.board.position + self.up * (RIDER_COM_HEIGHT - self.crouch_depth);

        if self.rail_regrab_cooldown == 0 && self.rider_vel.y <= 0.6 && self.board.board_caught {
            for (idx, rail) in env.rails.iter().enumerate() {
                if let Some(sample) = rail.closest_point(self.board.position) {
                    let flat =
                        Vec3::new(self.rider_vel.x, 0.0, self.rider_vel.z).normalize_or_zero();
                    let inside = sample.arc_t > 0.0 && sample.arc_t < 0.97;
                    if inside
                        && sample.distance <= rail.radius + self.config.rail_snap_radius
                        && self.board.position.y >= sample.point.y - 0.05
                        && flat.dot(sample.tangent).abs() > 0.8
                    {
                        let across = std::mem::take(&mut self.slide_yaw);
                        self.enter_grind(idx, sample, input, events);
                        if self.active_trick == Some(SkateTrick::Boardslide) {
                            // Goes on turning from where it is.
                            self.board.shuv_angle = across;
                        }
                        return;
                    }
                }
            }
        }

        let c = field.contact(self.board.position);
        if c.gap <= 0.0 && self.rider_vel.dot(c.normal) <= 0.0 {
            self.land_on_field(c, events);
        }
    }

    fn land_on_field(&mut self, c: FieldContact, events: &mut SkateStepEvents) {
        self.board.position -= c.normal * c.gap;
        self.surface_normal = c.normal;
        self.face(c.normal);
        let flip = wrap_angle_rad(self.board.flip_angle).abs();
        if flip > self.config.max_landing_angle_rad {
            self.trigger_bail(BailReason::InvertedLanding, flip, events);
            return;
        }
        self.landing_speed = -self.rider_vel.dot(c.normal);
        self.since_landing_s = 0.0;
        let roll = self.rider_vel - c.normal * self.rider_vel.dot(c.normal);
        let off = roll
            .normalize_or_zero()
            .cross(self.forward)
            .length()
            .clamp(0.0, 1.0)
            .asin();
        if roll.length() > 1.2 && off > self.config.max_landing_angle_rad {
            self.trigger_bail(BailReason::SidewaysLanding, off, events);
            return;
        }
        // Half a turn swaps which end leads, and with it the name of the stance.
        let half_turns = self.air.map_or(0, |a| (a.turned / PI).round() as i32);
        if half_turns % 2 != 0 && self.air.is_some_and(|a| !a.vert) {
            self.stance = match self.stance {
                FootStance::Regular => FootStance::Fakie,
                FootStance::Fakie => FootStance::Regular,
                other => other.after_revert(),
            };
        }
        // The last few degrees are pulled straight by the wheels.
        let speed = roll.length()
            * if roll.dot(self.forward) < 0.0 {
                -1.0
            } else {
                1.0
            };
        if let Some(dir) = (roll * speed.signum()).try_normalize() {
            self.forward = dir;
            self.face(c.normal);
        }
        self.rider_vel = self.forward * speed;
        self.state = SkateState::Rolling;
        let b = &mut self.board;
        b.linear_velocity = self.rider_vel;
        b.front_wheels_grounded = true;
        b.back_wheels_grounded = true;
        b.board_caught = true;
        b.flip_angle = 0.0;
        b.shuv_angle = 0.0;
        b.pitch_angle = 0.0;
        self.air = None;
        self.air_time_s = 0.0;
        if let Some(trick) = self.active_trick.take() {
            self.last_landed_trick = Some(trick);
            self.trick_history.push(trick);
            events.landed_trick = Some(trick);
        }
        self.pose_board(0.0);
        self.rider_pos = self.board.position + self.up * (RIDER_COM_HEIGHT - self.crouch_depth);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skate_v2::{GrindRail, SkateConfig};

    const LIP: f32 = 4.5;

    /// A half pipe along z: 4 m of flat, two 2.4 m transitions up to 75°.
    fn half_pipe() -> SkateField {
        SkateField::new(|x, _| {
            let (r, top) = (2.4_f32, 75_f32.to_radians());
            let s = (x.abs() - (LIP - r * top.sin())).clamp(0.0, r * top.sin()) / r;
            r * (1.0 - (1.0 - s * s).sqrt())
        })
    }

    fn rig(at: Vec3, vel: Vec3) -> SkateRigV2 {
        let mut rig = SkateRigV2::new(at, FootStance::Regular);
        rig.config = SkateConfig {
            rolling_drag: 0.0,
            min_pop_velocity: 2.8,
            max_pop_velocity: 3.8,
            ..SkateConfig::default()
        };
        rig.rider_vel = vel;
        rig.forward = vel.normalize_or(Vec3::Z);
        rig
    }

    fn env(field: SkateField) -> SkateEnvironment {
        SkateEnvironment {
            field: Some(field),
            ..SkateEnvironment::default()
        }
    }

    fn energy(r: &SkateRigV2) -> f32 {
        r.board.position.y * GRAVITY_MPS2 + 0.5 * r.rider_vel.length_squared()
    }

    #[test]
    fn coasting_in_a_half_pipe_keeps_its_energy() {
        let env = env(half_pipe());
        let mut r = rig(Vec3::ZERO, Vec3::X * 5.0);
        let before = energy(&r);
        for _ in 0..1200 {
            r.step_120hz(&SkateInput::default(), &env);
            assert_eq!(r.state, SkateState::Rolling);
            assert!(half_pipe().contact(r.board.position).gap.abs() < 0.01);
        }
        assert!(
            (energy(&r) / before - 1.0).abs() < 0.06,
            "{} -> {}",
            before,
            energy(&r)
        );
    }

    /// One wall: how high above the lip, how long, how far it turned, and the rig after.
    fn air(speed: f32, spin: f32) -> (f32, f32, f32, SkateRigV2) {
        let env = env(half_pipe());
        let mut r = rig(Vec3::ZERO, Vec3::X * speed);
        let lip = half_pipe().height(LIP, 0.0);
        let (mut time, mut top, mut turned) = (0.0, 0.0_f32, 0.0);
        for _ in 0..600 {
            let mut input = SkateInput::default();
            if r.state == SkateState::Airborne {
                input.left_stick.x = spin;
                input.grab = Some(SkateGrab::Indy);
                time = r.air_time_s;
                top = top.max(r.board.position.y - lip);
                turned = r.air.map_or(turned, |a| a.turned);
            } else if time > 0.0 {
                break;
            }
            r.step_120hz(&input, &env);
        }
        (top, time, turned, r)
    }

    #[test]
    fn a_half_turn_board_is_not_seen_to_jump_when_it_lands() {
        let env = env(SkateField::new(|_, _| 0.0));
        let mut r = rig(Vec3::ZERO, Vec3::Z * 5.0);
        let mut last = r.board_look().1;
        let mut landed = false;
        for i in 0..240 {
            let input = SkateInput {
                pop: (i == 10).then_some(SkateTrick::PopShuvit),
                strength: 0.6,
                ..SkateInput::default()
            };
            landed |= r.step_120hz(&input, &env).landed_trick.is_some();
            let look = r.board_look().1;
            assert!(last.angle_between(look) < 0.35, "step {i}");
            last = look;
        }
        assert!(landed);
        assert!(r.turned_round);
        assert!((last * Vec3::Z).z < -0.9);
    }

    #[test]
    fn a_fast_wall_gives_an_air_that_lands_back_on_the_wall() {
        let (top, time, _, r) = air(8.0, 0.0);
        assert!((0.8..2.0).contains(&top), "{top} m above the lip");
        assert!(time > 0.8, "{time}");
        assert_eq!(
            (r.state, r.last_landed_trick),
            (SkateState::Rolling, Some(SkateTrick::Air))
        );
        assert!(
            r.board.position.x < LIP && r.rider_vel.length() > 3.0,
            "{:?}",
            r.rider_vel
        );
    }

    #[test]
    fn spins_end_lined_up_with_the_wall() {
        for (spin, half_turns) in [(0.6, 1.0), (-0.6, 1.0), (1.0, 2.0)] {
            let (_, time, turned, r) = air(8.6, spin);
            assert_eq!(r.state, SkateState::Rolling, "spin {spin}");
            assert!(
                (turned.abs() / PI - half_turns).abs() < 0.12,
                "{spin}: {turned} rad in {time} s"
            );
        }
    }

    #[test]
    fn flips_are_caught_and_landed_on_a_slope() {
        let env = env(SkateField::new(|x, z| 0.08 * x - 0.05 * z));
        for trick in [
            SkateTrick::Kickflip,
            SkateTrick::Heelflip,
            SkateTrick::Treflip,
            SkateTrick::VarialKickflip,
        ] {
            let mut r = rig(Vec3::ZERO, Vec3::Z * 5.0);
            let (mut caught, mut landed) = (0, None);
            for i in 0..200 {
                let input = SkateInput {
                    load: i < 40,
                    pop: (i == 40).then_some(trick),
                    ..SkateInput::default()
                };
                let e = r.step_120hz(&input, &env);
                caught += i32::from(e.caught_board);
                landed = landed.or(e.landed_trick);
                if e.caught_board {
                    assert_eq!(r.state, SkateState::Airborne);
                }
            }
            assert_eq!(
                (caught, landed, r.state),
                (1, Some(trick), SkateState::Rolling)
            );
        }
    }

    #[test]
    fn a_kicker_throws_and_a_curb_stops() {
        let kicker = env(SkateField::new(|_, z| {
            if (0.0..2.0).contains(&z) {
                0.15 * z * z
            } else {
                0.0
            }
        }));
        let mut r = rig(Vec3::new(0.0, 0.0, -3.0), Vec3::Z * 7.0);
        let mut far = 0.0_f32;
        for _ in 0..300 {
            r.step_120hz(&SkateInput::default(), &kicker);
            if r.state == SkateState::Airborne {
                far = far.max(r.board.position.z);
            }
        }
        assert!(
            far > 5.0 && r.state == SkateState::Rolling,
            "{far} {:?}",
            r.state
        );

        let curb = env(SkateField::new(|_, z| if z > 0.0 { 0.4 } else { 0.0 }));
        let mut r = rig(Vec3::new(0.0, 0.0, -2.0), Vec3::Z * 5.0);
        for _ in 0..120 {
            r.step_120hz(&SkateInput::default(), &curb);
        }
        assert_eq!(r.state, SkateState::Bailed);
        assert!(r.board.position.z < 0.5);
    }

    #[test]
    fn an_ollie_onto_a_ledge_grinds_it_and_rolls_away() {
        let mut env = env(SkateField::new(|x, z| {
            if x.abs() < 0.3 && (0.0..4.0).contains(&z) {
                0.40
            } else {
                0.0
            }
        }));
        env.rails.push(GrindRail::segment(
            Vec3::new(-0.28, 0.40, 0.0),
            Vec3::new(-0.28, 0.40, 4.0),
            0.02,
        ));
        let mut r = rig(Vec3::new(-0.42, 0.0, -3.4), Vec3::Z * 5.5);
        let mut ground = 0;
        for i in 0..400 {
            let input = SkateInput {
                load: i < 40,
                pop: (i == 40).then_some(SkateTrick::Ollie),
                ..SkateInput::default()
            };
            r.step_120hz(&input, &env);
            ground += i32::from(r.state == SkateState::Grinding);
            assert!(!r.board.position.is_nan());
        }
        assert!(
            ground > 40,
            "{ground} steps on the ledge, {:?}",
            r.trick_history
        );
        assert_eq!(r.state, SkateState::Rolling);
    }
}
