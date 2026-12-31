// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The skater's body, worked out from the ride.
//!
//! No clips: every frame the hips, trunk, arms, legs and head are placed from
//! what the [`SkateRigV2`] does. The feet belong to the deck (or the flick, or
//! the ground when pushing), the hips ride over them on springs, the trunk
//! folds to keep the weight over the board, and the arms and head answer both.
//! The body leans the way the force under it points, so carves and transitions
//! look right by themselves.
//!
//! All sizes are for a 1.75 m body and scaled to the person.

use crate::board::deck_top;
use bevy_math::{Mat3, Quat, Vec3};
use foreplay_motion::body::{BodyDriver, BodyPose, GENNY};
use foreplay_motion::ik::limb;
use foreplay_motion::joints::Ankle;
use foreplay_motion::own;
use foreplay_motion::runout::Runout;
use foreplay_motion::skeleton::{Globals, Skeleton};
use foreplay_people::motion::curl_fingers;
use foreplay_people::mover::{body_bones, pose_spec};
use foreplay_people::{Person, PoseSpec};
use foreplay_physics::skate_v2::{
    DECK_HALF_WIDTH, DECK_RIDE_HEIGHT, GRAVITY_MPS2, SkateGrab, SkateInput, SkateRigV2, SkateState,
    SkateTrick,
};
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

/// Height of the floor (`m`) below a point.
#[derive(Clone)]
struct Floor(Arc<dyn Fn(Vec3) -> f32 + Send + Sync>);

impl std::fmt::Debug for Floor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Floor")
    }
}

/// What somebody on a wave wants to do and what the wave does to them. With it in
/// [`Rider::sea`] the eyes, shoulders and hips go first and the board comes after.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sea {
    /// The turn that is asked for, before the board has made it: 1 hard to the toes, -1 to the heels.
    pub turn: f32,
    /// Side the wall of the wave stands on: 1 at the toes, -1 at the heels.
    pub wall: f32,
    /// How far the body is bent for speed or to fit under the lip, 0 to 1.
    pub low: f32,
    /// How far inside the tube, 0 to 1.
    pub tube: f32,
    /// Weight on the tail to slow down.
    pub stall: f32,
    /// Seconds in the air and how near the water is again, 0 to 1.
    pub air: Option<(f32, f32)>,
    /// Where the eyes go, world.
    pub eyes: Vec3,
    /// Water a hand may touch, front and back, world.
    pub water: [Option<Vec3>; 2],
}

/// How long the feet take to come down onto a board that has flipped (`s`):
/// its edge is out of their way by then.
const MEET_S: f32 = 0.11;
/// Ankle joint over the sole, and from there forward to the middle of the foot.
const ANKLE: f32 = 0.08;
const MID_FOOT: f32 = 0.04;
const UPPER_ARM: f32 = 0.28;
const FOREARM: f32 = 0.26;

/// A damped spring that follows its target.
#[derive(Clone, Copy, Debug, Default)]
struct Spring {
    x: f32,
    v: f32,
}

impl Spring {
    fn follow(&mut self, to: f32, hz: f32, damping: f32, dt: f32) {
        let w = TAU * hz;
        self.v += (w * w * (to - self.x) - 2.0 * damping * w * self.v) * dt;
        self.x += self.v * dt;
    }
}

/// One arm: out to the side, forward, elbow (`rad`).
#[derive(Clone, Copy, Debug, Default)]
struct Arm {
    out: f32,
    ahead: f32,
    elbow: f32,
}

/// The stance as a handful of numbers; the springs run on these.
#[derive(Clone, Copy, Debug)]
struct Stance {
    /// Hip joints above the deck (`m`).
    hips: f32,
    /// Hips along the board, to the nose, and to the toes (`m`).
    along: f32,
    toes: f32,
    /// Trunk bent forward, and sideways to the nose (`rad`).
    fold: f32,
    side: f32,
    /// Pelvis and shoulders turned from square to the nose (`rad`).
    pelvis: f32,
    shoulders: f32,
    /// Front and back arm.
    arms: [Arm; 2],
}

const NUMBERS: usize = 13;

impl Stance {
    fn pack(&self) -> [f32; NUMBERS] {
        let [f, b] = self.arms;
        [
            self.hips,
            self.along,
            self.toes,
            self.fold,
            self.side,
            self.pelvis,
            self.shoulders,
            f.out,
            f.ahead,
            f.elbow,
            b.out,
            b.ahead,
            b.elbow,
        ]
    }

    fn unpack(v: [f32; NUMBERS]) -> Self {
        let arm = |i: usize| Arm {
            out: v[i],
            ahead: v[i + 1],
            elbow: v[i + 2].clamp(0.05, 2.5),
        };
        Self {
            hips: v[0],
            along: v[1],
            toes: v[2],
            fold: v[3],
            side: v[4],
            pelvis: v[5],
            shoulders: v[6],
            arms: [arm(7), arm(10)],
        }
    }
}

/// Speed (`Hz`) and damping of each number's spring: legs and hips quick, arms
/// loose enough to swing past.
const SPRINGS: [(f32, f32); NUMBERS] = [
    (4.6, 0.85),
    (3.4, 0.9),
    (4.0, 0.9),
    (3.4, 0.85),
    (2.6, 0.8),
    (3.0, 0.9),
    (2.7, 0.75),
    (2.5, 0.55),
    (2.2, 0.55),
    (2.3, 0.6),
    (2.3, 0.55),
    (2.0, 0.55),
    (2.1, 0.6),
];

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// 0 → 1 → 0 over `x` in 0..1.
fn bell(x: f32) -> f32 {
    if (0.0..1.0).contains(&x) {
        (PI * x).sin().powi(2)
    } else {
        0.0
    }
}

/// A turn that takes `y` up and `z` as nearly forward as it can.
fn basis(y: Vec3, z: Vec3) -> Quat {
    let y = y.normalize_or(Vec3::Y);
    let x = y.cross(z).normalize_or(y.any_orthonormal_vector());
    Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y))).normalize()
}

/// Everything the body needs to know about this moment of the ride.
#[derive(Clone, Copy, Debug)]
struct Ride {
    board: (Vec3, Quat),
    /// Turn of the board as the feet stand on it, the front foot at +Z.
    deck: Quat,
    /// Up and nose of the rider's frame (without the flips of the board).
    up: Vec3,
    nose: Vec3,
    velocity: Vec3,
    state: SkateState,
    /// Seconds into the flight.
    air_t: f32,
    /// Catch time, turns about the long axis, any turn at all.
    catch_s: f32,
    flips: f32,
    spins: bool,
    grab: Option<SkateGrab>,
    reach: f32,
    push: f32,
    /// Spin speed (`rad/s`).
    turn_rate: f32,
    /// Way it will roll after a flight out of a bowl.
    land: Option<Vec3>,
}

/// The skater's body. Call [`Rider::follow`] after every step of the rig and
/// [`Rider::pose`] when it is drawn.
#[derive(Clone, Debug)]
pub struct Rider {
    /// Right foot forward.
    pub goofy: bool,
    /// 0 stands on a skateboard; 1 stands on a surfboard: feet wide apart,
    /// knees deep, hands out over the rails.
    pub surf: f32,
    /// The wave under a surfer, new for every step.
    pub sea: Option<Sea>,
    /// Seconds since the asked turn changed sides, and which way it went.
    turned: (f32, f32),
    /// Hands on the water: how far they are there, and where, from the board.
    touch: [(f32, Vec3); 2],
    /// and how fast that place moves.
    drift: [Vec3; 2],
    /// Body size over 1.75 m.
    scale: f32,
    skeleton: Skeleton,
    springs: [Spring; NUMBERS],
    /// Which way the weight presses, unit.
    lean: Vec3,
    force: Vec3,
    last_velocity: Vec3,
    last_nose: Vec3,
    /// Left over from a turn the rig makes at once (a revert), eased out.
    swing: Spring,
    last_turn: f32,
    /// Seconds since the rig last changed what it does.
    held: f32,
    /// What the springs are asked for, without corners.
    asked: [f32; NUMBERS],
    /// Board as the rig has it, and what is left of its last jump (`m`, `rad`).
    rig_board: (Vec3, Quat),
    jolt: (Vec3, Vec3),
    /// Turning speed of the hips (`rad/s`).
    yaw_rate: f32,
    last_hips: Vec3,
    /// Feet moved from riding to popping place, 0..1.
    set: Spring,
    /// How far the front foot has slid back up to the bolts, 0..1.
    slide: f32,
    look: Vec3,
    /// Head against chest: to the side and down (`rad`).
    neck: [Spring; 2],
    /// Feet against the board's place and the rider's frame, and how much they
    /// are eased (`s`).
    steps: [(Vec3, Quat); 2],
    ease: f32,
    ride: Ride,
    clock: f32,
    wheel: f32,
    /// Height of the floor below a point, for running out a fall.
    floor: Option<Floor>,
    runout: Option<Runout>,
}

impl Rider {
    /// `scale` is the leg length over that of the 1.75 m motion skeleton.
    #[must_use]
    pub fn new(rig: &SkateRigV2, scale: f32, goofy: bool) -> Self {
        let ride = Ride {
            board: rig.board_look(),
            deck: rig.board_look().1,
            up: rig.up,
            nose: rig.forward,
            velocity: rig.rider_vel,
            state: rig.state,
            air_t: 0.0,
            catch_s: 0.0,
            flips: 0.0,
            spins: false,
            grab: None,
            reach: 0.0,
            push: 0.0,
            turn_rate: 0.0,
            land: None,
        };
        let mut rider = Self {
            goofy,
            surf: 0.0,
            sea: None,
            turned: (9.0, 0.0),
            touch: [(0.0, Vec3::ZERO); 2],
            drift: [Vec3::ZERO; 2],
            scale,
            skeleton: own::skeleton().scaled(scale),
            springs: [Spring::default(); NUMBERS],
            lean: rig.up,
            force: rig.up * GRAVITY_MPS2,
            last_velocity: rig.rider_vel,
            last_nose: rig.forward,
            swing: Spring::default(),
            last_turn: 0.0,
            set: Spring::default(),
            slide: 0.0,
            look: rig.forward,
            neck: [Spring::default(); 2],
            steps: [(Vec3::ZERO, Quat::IDENTITY); 2],
            ease: 0.0,
            ride,
            clock: 0.0,
            wheel: 0.0,
            floor: None,
            runout: None,
            held: 10.0,
            asked: [0.0; NUMBERS],
            rig_board: rig.board_look(),
            jolt: (Vec3::ZERO, Vec3::ZERO),
            yaw_rate: 0.0,
            last_hips: rig.forward,
        };
        let start = rider.stance(rig, &SkateInput::default()).pack();
        rider.asked = start;
        rider.steps = rider.steps_wanted();
        for (s, x) in rider.springs.iter_mut().zip(start) {
            s.x = x;
        }
        rider
    }

    /// What the skater runs on when the board stops without them.
    #[must_use]
    pub fn on_floor(mut self, height: impl Fn(Vec3) -> f32 + Send + Sync + 'static) -> Self {
        self.floor = Some(Floor(Arc::new(height)));
        self
    }

    /// Off the board and on foot.
    #[must_use]
    pub fn runout(&self) -> Option<&Runout> {
        self.runout.as_ref()
    }

    /// A wall in front of somebody on foot: no further that way.
    pub fn halt(&mut self) {
        if let Some(run) = &mut self.runout {
            run.halt();
        }
    }

    /// The nose-to-toes sign: which way the chest faces across the board.
    fn sign(&self) -> f32 {
        if self.goofy { -1.0 } else { 1.0 }
    }

    /// The rig moved on by `dt`.
    pub fn follow(&mut self, rig: &SkateRigV2, input: &SkateInput, dt: f32) {
        if !dt.is_finite() || dt <= 1e-6 {
            return;
        }
        self.clock += dt;
        if rig.state == SkateState::Bailed {
            // The feet let go at once; the body keeps the speed it had.
            if self.runout.is_none() {
                self.runout = Runout::new(&self.skeleton, &self.pose(), self.last_velocity);
            }
            self.ride.board = rig.board_look();
            self.ride.state = rig.state;
            self.ride.reach = 0.0;
            let flat = rig.board.position.y - DECK_RIDE_HEIGHT;
            let floor = self.floor.clone();
            if let Some(run) = &mut self.runout {
                match floor {
                    Some(f) => run.step(dt, &|p| (f.0)(p)),
                    None => run.step(dt, &|_| flat),
                }
            }
            return;
        }
        self.runout = None;
        // Rolling up a curve the four wheels touch and the middle hangs.
        let bend = if rig.state == SkateState::Airborne {
            0.0
        } else {
            self.bend(rig, dt)
        };
        let mut board = rig.board_look();
        board.0 += rig.up * bend;
        // The rig locks onto a rail or a landing at once; what is seen glides in.
        let (at, turn) = std::mem::replace(&mut self.rig_board, board);
        self.held += dt;
        if rig.state != self.ride.state {
            self.held = 0.0;
            self.jolt.0 += at + self.last_velocity * dt - board.0;
            let turned = (turn * board.1.inverse()).to_scaled_axis();
            if turned.length() < 0.9 {
                self.jolt.1 += turned;
            }
        }
        let fade = (-dt / 0.045).exp();
        self.jolt = (self.jolt.0 * fade, self.jolt.1 * fade);
        board.0 += self.jolt.0;
        board.1 = Quat::from_scaled_axis(self.jolt.1) * board.1;

        // A revert turns the rig at once; the body takes a moment.
        let jump = rig
            .up
            .dot(self.last_nose.cross(rig.forward))
            .atan2(self.last_nose.dot(rig.forward));
        // Beyond the turn it is in anyway.
        let more = jump - self.last_turn;
        if more.abs() > 0.03 {
            self.swing.x -= more;
        } else {
            self.last_turn = jump;
        }
        self.last_nose = rig.forward;
        self.swing.follow(0.0, 3.0, 1.0, dt);
        let across = rig.slide_yaw
            + if rig.active_trick == Some(SkateTrick::Boardslide) {
                rig.board.shuv_angle
            } else {
                0.0
            };
        // Across the board's way the hips follow the feet, not all the way.
        let nose = Quat::from_axis_angle(rig.up, self.swing.x + across * 0.86) * rig.forward;
        let turning = rig
            .up
            .dot(self.last_hips.cross(nose))
            .atan2(self.last_hips.dot(nose))
            / dt;
        self.last_hips = nose;
        let yaw_kick = ((turning - self.yaw_rate) * 0.35).clamp(-1.2, 1.2);
        self.yaw_rate += yaw_kick;

        let kick = (rig.rider_vel - self.last_velocity) / dt;
        self.last_velocity = rig.rider_vel;
        let felt = if rig.state == SkateState::Airborne {
            Vec3::ZERO
        } else {
            kick.clamp_length_max(28.0) + Vec3::Y * GRAVITY_MPS2
        };
        self.force += (felt - self.force) * (dt / 0.07).min(1.0);
        let weight = (self.force.length() / GRAVITY_MPS2).min(1.0);
        let want = rig
            .up
            .lerp(self.force.normalize_or(rig.up), 0.85 * weight)
            .normalize_or(rig.up);
        let off = want.angle_between(rig.up);
        let want = if off > 0.5 {
            rig.up.lerp(want, 0.5 / off).normalize()
        } else {
            want
        };
        self.lean = self
            .lean
            .lerp(want, (dt / 0.075).min(1.0))
            .normalize_or(rig.up);

        let air = rig.air;
        // A board caught half a turn round is stood on the other way: what was
        // the tail is under the front foot.
        let spins = air.is_some_and(|a| a.spec.flips != 0.0 || a.spec.shuvs != 0.0);
        let halves = if spins {
            (rig.board.shuv_angle / PI).round()
        } else {
            0.0
        };
        // Feet leave the board and meet it again the way they stand on it, not
        // the way it lies in the middle of a flip.
        let deck = if spins && air.is_some_and(|a| a.t < a.catch_s()) {
            basis(rig.up, nose) * Quat::from_rotation_x(-rig.board.pitch_angle)
        } else {
            board.1 * Quat::from_rotation_y(-PI * (halves + f32::from(u8::from(rig.turned_round))))
        };
        self.ride = Ride {
            board,
            deck,
            up: rig.up,
            nose,
            velocity: rig.rider_vel,
            state: rig.state,
            air_t: air.map_or(0.0, |a| a.t),
            catch_s: air.map_or(0.0, |a| a.catch_s()),
            flips: air.map_or(0.0, |a| a.spec.flips),
            spins,
            grab: rig.grab,
            reach: smooth(rig.grab_reach),
            push: rig.push_phase,
            turn_rate: air.map_or(0.0, |a| a.turn_rate),
            land: air.filter(|a| a.vert).map(|a| a.roll_to),
        };
        let popped = rig.state == SkateState::Airborne
            && air.is_some_and(|a| a.spec.pop != 0.0 && a.share() < 0.55);
        let set = if input.load || popped { 1.0 } else { 0.0 };
        self.set.follow(set, 2.6, 1.0, dt);
        self.slide = if self.ride.state == SkateState::Airborne {
            self.slide.max(smooth((self.ride.air_t - 0.03) / 0.12))
        } else {
            // By the time it is wound up again the foot is back.
            self.slide * (-dt / 0.16).exp()
        };

        if let Some(sea) = self.sea {
            self.turned.0 += dt;
            if sea.turn.abs() > 0.2 && sea.turn.signum() != self.turned.1 {
                self.turned = (0.0, sea.turn.signum());
            }
            for ((now, speed), want) in self.touch.iter_mut().zip(&mut self.drift).zip(sea.water) {
                let k = (dt * if want.is_some() { 3.6 } else { 3.0 }).min(1.0);
                now.0 = (now.0 + if want.is_some() { k } else { -k }).clamp(0.0, 1.0);
                if let Some(p) = want {
                    let p = p - self.ride.board.0;
                    if now.0 <= k {
                        (now.1, *speed) = (p, Vec3::ZERO);
                    }
                    const QUICK: f32 = 13.0;
                    *speed += ((p - now.1) * QUICK * QUICK - *speed * 2.0 * QUICK) * dt;
                    now.1 += *speed * dt;
                }
            }
        }
        let to = self.stance(rig, input).pack();
        let quick = if self.ride.state == SkateState::Airborne {
            1.25
        } else {
            1.0
        };
        for (a, to) in self.asked.iter_mut().zip(to) {
            *a += (to - *a) * (dt / 0.045).min(1.0);
        }
        // Arms are weights on strings: they float when the body drops, sink
        // when it is pressed, and the chest comes round after the hips.
        let press = (self.force.dot(rig.up) - GRAVITY_MPS2 * rig.up.y).clamp(-10.0, 24.0);
        for i in [7, 10] {
            self.springs[i].v -= press / 0.42 * self.springs[i].x.clamp(0.1, 1.5).sin() * dt;
            self.springs[i + 2].v -= press * 0.9 * dt;
        }
        self.springs[6].v -= yaw_kick * self.sign() * 0.45;
        // On a wave the shoulders lead and the hips come after them.
        let lead = |i: usize| match i {
            _ if self.sea.is_none() => 1.0,
            5 => 0.78,
            6 => 1.30,
            _ => 1.0,
        };
        for (i, ((s, to), (hz, damping))) in self.springs.iter_mut().zip(self.asked).zip(SPRINGS).enumerate() {
            s.follow(to, hz * quick * 1.12 * lead(i), damping, dt);
        }
        // The head turns no faster than a neck does.
        let look = self.gaze(input);
        let off = self.look.angle_between(look);
        let step = (off * (dt / 0.11)).min(8.0 * dt);
        if off > 1e-4 {
            let axis = self.look.cross(look);
            let axis = axis.try_normalize().unwrap_or(rig.up);
            self.look = (Quat::from_axis_angle(axis, step) * self.look).normalize();
        }
        self.wheel += rig.speed_along() * dt / crate::board::WHEEL_RADIUS;

        // Feet in the air or on the ground move in curves, on the deck they stay.
        let free = self.ride.push > 0.0
            || self.ride.state == SkateState::Airborne && self.ride.spins
            || rig.state != SkateState::Airborne && rig.since_landing_s < 0.10;
        let ease = if free { 0.016 } else { 0.0 };
        self.ease += (ease - self.ease) * (dt / 0.03).min(1.0);
        let k = 1.0 - (-dt / self.ease.max(1e-4)).exp();
        let wanted = self.steps_wanted();
        for (now, to) in self.steps.iter_mut().zip(wanted) {
            *now = (now.0.lerp(to.0, k), now.1.slerp(to.1, k));
        }

        let chest = {
            let s = Stance::unpack(self.springs.map(|s| s.x));
            let g = self.place(&s, &self.feet());
            g.rot[self.joint("Chest")] * Quat::from_rotation_x(-s.fold * 0.5)
        };
        let to = chest.inverse() * self.look;
        let mut side = to.x.atan2(to.z);
        // Nearly behind: stay with the shoulder it looks over.
        if side.abs() > 2.2 && side * self.neck[0].x < 0.0 {
            side = -side;
        }
        let down = (-to.y).clamp(-1.0, 1.0).asin();
        self.neck[0].follow(side.clamp(-1.25, 1.25), 2.8, 0.9, dt);
        self.neck[1].follow(down.clamp(-0.55, 0.85), 2.8, 0.9, dt);
    }

    fn frame(&self) -> Quat {
        basis(self.ride.up, self.ride.nose)
    }

    fn steps_wanted(&self) -> [(Vec3, Quat); 2] {
        let back = self.frame().inverse();
        self.stand()
            .map(|(at, turn)| (back * (at - self.ride.board.0), back * turn))
    }

    /// Both feet, front first: ankle and turn, world.
    fn feet(&self) -> [(Vec3, Quat); 2] {
        let frame = self.frame();
        self.steps
            .map(|(at, turn)| (self.ride.board.0 + frame * at, frame * turn))
    }

    fn bend(&self, rig: &SkateRigV2, dt: f32) -> f32 {
        // Turning up by `w` rad/s at speed `v` is a curve of `w / v`.
        let v = rig.rider_vel.length();
        if v < 0.5 || dt <= 0.0 {
            return 0.0;
        }
        let w = (rig.rider_vel - self.last_velocity).dot(rig.up) / dt / v;
        (w / v).clamp(0.0, 0.6) * crate::board::TRUCK_Z.powi(2) * 0.5
    }

    /// The board as drawn, and how far its wheels have turned (`rad`).
    #[must_use]
    pub fn board(&self) -> (Vec3, Quat, f32) {
        (self.ride.board.0, self.ride.board.1, self.wheel)
    }

    /// This rider and `next`, a step of the rig later, `t` of the way across.
    #[must_use]
    pub fn between(&self, next: &Self, t: f32) -> Self {
        let mut r = self.clone();
        if let (Some(a), Some(b)) = (&self.runout, &next.runout) {
            r.runout = Some(a.between(b, t));
        }
        for (a, b) in r.springs.iter_mut().zip(&next.springs) {
            a.x += (b.x - a.x) * t;
        }
        for (a, b) in r.touch.iter_mut().zip(&next.touch) {
            *a = (a.0 + (b.0 - a.0) * t, a.1.lerp(b.1, t));
        }
        let (a, b) = (&self.ride, &next.ride);
        let mix = |a: f32, b: f32| a + (b - a) * t;
        r.lean = self.lean.lerp(next.lean, t).normalize_or(self.lean);
        r.look = self.look.lerp(next.look, t).normalize_or(self.look);
        r.set.x = mix(self.set.x, next.set.x);
        r.slide = mix(self.slide, next.slide);
        for (a, b) in r.neck.iter_mut().zip(&next.neck) {
            a.x = mix(a.x, b.x);
        }
        for (a, b) in r.steps.iter_mut().zip(&next.steps) {
            *a = (a.0.lerp(b.0, t), a.1.slerp(b.1, t));
        }
        r.clock = mix(self.clock, next.clock);
        r.wheel = mix(self.wheel, next.wheel);
        r.ride.board = (a.board.0.lerp(b.board.0, t), a.board.1.slerp(b.board.1, t));
        r.ride.deck = a.deck.slerp(b.deck, t);
        r.ride.up = a.up.lerp(b.up, t).normalize_or(a.up);
        r.ride.nose = a.nose.lerp(b.nose, t).normalize_or(a.nose);
        r.ride.reach = mix(a.reach, b.reach);
        // The stride and the flight end in one step: do not run backwards.
        if b.push > a.push {
            r.ride.push = mix(a.push, b.push);
        }
        if b.air_t > a.air_t {
            r.ride.air_t = mix(a.air_t, b.air_t);
        }
        r
    }

    /// How far the fingers are closed (`0..1`).
    #[must_use]
    pub fn curl(&self) -> f32 {
        0.30 + 0.35 * self.ride.reach
    }

    /// Slow drift, so that nobody holds a pose like a statue.
    fn sway(&self, k: f32) -> f32 {
        (self.clock * (1.7 + 0.31 * k) + k * 2.1).sin() * 0.6
            + (self.clock * (2.9 + 0.23 * k) + k * 4.7).sin() * 0.4
    }

    /// The stance this moment asks for.
    fn stance(&self, rig: &SkateRigV2, input: &SkateInput) -> Stance {
        let deg = |out: f32, ahead: f32, elbow: f32| Arm {
            out: out.to_radians(),
            ahead: ahead.to_radians(),
            elbow: elbow.to_radians(),
        };
        let speed = rig.rider_vel.length();
        let heavy = (self.force.length() / GRAVITY_MPS2 - 1.0).clamp(0.0, 1.5);
        let backward = rig.speed_along() < -0.3;
        // Rolling along.
        let mut s = Stance {
            hips: 0.655 - 0.05 * (speed / 8.0).min(1.0) - 0.13 * heavy,
            along: 0.01,
            toes: -0.02,
            fold: 0.42 + 0.05 * (speed / 8.0).min(1.0) + 0.25 * heavy,
            side: 0.02,
            pelvis: 0.38,
            shoulders: 0.66,
            arms: [deg(33.0, 6.0, 38.0), deg(26.0, -14.0, 34.0)],
        };
        // Nobody stands still on a board.
        s.hips += 0.012 * self.sway(0.0);
        s.fold += 0.030 * self.sway(1.0);
        s.shoulders += 0.055 * self.sway(2.0);
        s.side += 0.020 * self.sway(3.0);
        for (i, a) in s.arms.iter_mut().enumerate() {
            let k = i as f32;
            a.out += 0.10 * self.sway(4.0 + k);
            a.ahead += 0.09 * self.sway(6.0 + k);
            a.elbow += 0.12 * self.sway(8.0 + k);
        }
        // Up a wall the legs push the board on.
        let climb = rig.rider_vel.y / speed.max(1.0);
        if climb > 0.35 {
            s.hips += 0.14 * (climb - 0.35) / 0.65;
        }
        if backward {
            s.pelvis = -0.15;
            s.shoulders = -0.25;
        }
        // Into a turn: heel side sits back, toe side presses in.
        let turn = input.left_stick.x.clamp(-1.0, 1.0);
        s.arms[0].out += 0.25 * turn.abs();
        s.arms[1].out += 0.35 * turn.abs();
        s.shoulders += 0.22 * turn * self.sign() * if backward { -1.0 } else { 1.0 };
        s.hips -= 0.05 * turn.abs();
        let low = self.surf.clamp(0.0, 1.0);
        s.hips -= 0.08 * low + 0.06 * rig.crouch_depth * low;
        s.fold += 0.06 * low;
        s.arms[0].out += 0.45 * low;
        s.arms[0].ahead += 0.25 * low;
        s.arms[1].out += 0.55 * low;

        match rig.state {
            _ if self.sea.is_some() => self.on_the_wave(heavy, &mut s),
            SkateState::Airborne => self.in_the_air(rig, input, &mut s),
            SkateState::Grinding => {
                // Soft onto it, then up a little and always correcting.
                let on = 1.0 - smooth((self.held - 0.05) / 0.45);
                let wobble = rig.balance_meter + 0.42 * self.sway(1.5);
                s.hips = 0.60 - 0.11 * on + 0.018 * self.sway(0.5);
                s.fold = 0.44 + 0.22 * on + 0.05 * self.sway(2.5);
                s.side = 0.09 * wobble;
                s.arms = [
                    deg(
                        64.0 + 24.0 * wobble + 12.0 * on,
                        4.0 + 9.0 * self.sway(3.5),
                        28.0,
                    ),
                    deg(
                        58.0 - 24.0 * wobble + 14.0 * on,
                        -6.0 - 9.0 * self.sway(4.5),
                        36.0,
                    ),
                ];
                if rig.active_trick == Some(SkateTrick::Boardslide) {
                    s.pelvis = -0.1;
                    // The chest keeps looking down the rail.
                    s.shoulders = -0.52 + 0.10 * self.sway(5.5) - 0.12 * on;
                    s.hips -= 0.03;
                } else if rig.active_trick == Some(SkateTrick::FiveO) {
                    s.along = -0.17;
                } else if rig.active_trick == Some(SkateTrick::Nosegrind) {
                    s.along = 0.17;
                }
            }
            SkateState::Manual | SkateState::NoseManual => {
                let end = if rig.state == SkateState::Manual {
                    -1.0
                } else {
                    1.0
                };
                let wobble = 0.5 * self.sway(1.0) + rig.balance_meter;
                s.hips = 0.62;
                s.along = 0.185 * end + 0.02 * wobble;
                s.fold = 0.40;
                s.side = -0.10 * end - 0.06 * wobble;
                s.arms = [
                    deg(64.0 + 16.0 * wobble, 8.0, 26.0),
                    deg(58.0 - 18.0 * wobble, -4.0, 30.0),
                ];
            }
            _ => {}
        }
        // Winding up for the pop: down over the board, arms low.
        if input.load && rig.state != SkateState::Airborne {
            let k = smooth(rig.load_s / 0.26);
            s.hips += (0.44 - s.hips) * k;
            s.fold += (0.80 - s.fold) * k;
            s.along += 0.02 * k;
            s.shoulders += (0.42 - s.shoulders) * k;
            s.arms = [deg(20.0, 24.0, 26.0), deg(24.0, -34.0, 30.0)];
        }
        // Pushing: chest to the nose, weight on the front leg, arms walk.
        let p = rig.push_phase;
        if p > 0.0 {
            let k = smooth(p / 0.18) * (1.0 - smooth((p - 0.74) / 0.24));
            let step = ((p - 0.48) * TAU).sin();
            let mix = |a: f32, b: f32| a + (b - a) * k;
            s.hips = mix(s.hips, 0.70 - 0.05 * bell((p - 0.2) / 0.5));
            s.fold = mix(s.fold, 0.52);
            s.pelvis = mix(s.pelvis, 1.22);
            s.shoulders = mix(s.shoulders, 1.30);
            s.along = mix(s.along, 0.13);
            s.toes = mix(s.toes, 0.035);
            let walk = [deg(20.0, -34.0 * step, 48.0), deg(20.0, 36.0 * step, 46.0)];
            for (a, w) in s.arms.iter_mut().zip(walk) {
                *a = Arm {
                    out: mix(a.out, w.out),
                    ahead: mix(a.ahead, w.ahead),
                    elbow: mix(a.elbow, w.elbow),
                };
            }
        }
        // Taking the landing with the knees, then standing up again.
        if rig.state != SkateState::Airborne && rig.since_landing_s < 1.0 && !input.load {
            let hard = (rig.landing_speed / 3.6).clamp(0.25, 1.25);
            let k = 1.0 - smooth((rig.since_landing_s - 0.10) / 0.62);
            s.hips -= 0.24 * hard * k;
            s.fold += 0.42 * hard * k;
            s.arms[0].out += 0.30 * hard * k;
            s.arms[1].out += 0.30 * hard * k;
        }
        s.hips = s.hips.clamp(0.34, 0.83);
        s
    }

    /// Surfing. A turn is wound up from the top of the body: the eyes are where it will end,
    /// the front arm and the shoulders swing there, the hips follow and the knees press.
    fn on_the_wave(&self, heavy: f32, s: &mut Stance) {
        let Some(sea) = self.sea else { return };
        let deg = |out: f32, ahead: f32, elbow: f32| Arm {
            out: out.to_radians(),
            ahead: ahead.to_radians(),
            elbow: elbow.to_radians(),
        };
        let mix = |a: f32, b: f32, k: f32| a + (b - a) * k;
        let arm = |a: &mut Arm, b: Arm, k: f32| {
            *a = Arm {
                out: mix(a.out, b.out, k),
                ahead: mix(a.ahead, b.ahead, k),
                elbow: mix(a.elbow, b.elbow, k),
            };
        };
        let (toes, heels) = (sea.turn.clamp(0.0, 1.0), (-sea.turn).clamp(0.0, 1.0));
        let hard = toes.max(heels);
        // Trimming: weight over both feet, chest half way to the nose, hands low and wide.
        let loose = 1.0 - 0.6 * hard.max(sea.tube);
        s.hips = 0.60 + 0.016 * self.sway(0.0) * loose - 0.12 * heavy;
        s.fold = 0.44 + 0.035 * self.sway(1.0) * loose + 0.22 * heavy;
        s.along = -0.015;
        s.toes = -0.01;
        s.side = 0.03 + 0.03 * self.sway(3.0) * loose;
        s.pelvis = 0.50;
        s.shoulders = 0.84 + 0.05 * self.sway(2.0) * loose;
        let drift = |k: f32| 7.0 * loose * self.sway(k);
        s.arms = [
            deg(52.0 + drift(4.0), 26.0 + drift(6.0), 34.0 + drift(8.0)),
            deg(48.0 + drift(5.0), -8.0 + drift(7.0), 46.0 + drift(9.0)),
        ];
        // Bent and stretched for speed: the arms swing up as the legs push.
        let push = sea.low - 0.35;
        s.hips -= 0.17 * push;
        s.fold += 0.20 * push;
        s.along += 0.03 * (1.0 - hard);
        for a in &mut s.arms {
            a.out -= 0.35 * push;
        }
        // To the toes: chest open to the inside of the turn, front hand up where it will go,
        // the other down over the water.
        s.shoulders -= 0.52 * toes;
        s.pelvis -= 0.20 * toes;
        s.hips -= 0.085 * toes;
        s.fold += 0.24 * toes;
        s.toes += 0.035 * toes;
        arm(&mut s.arms[0], deg(88.0, 34.0, 20.0), 0.85 * toes);
        arm(&mut s.arms[1], deg(34.0, 30.0, 14.0), 0.85 * toes);
        // To the heels: the front arm swings across and round behind, the seat goes down and
        // the back leg pushes the tail out.
        s.shoulders += 0.62 * heels;
        s.pelvis += 0.30 * heels;
        s.hips -= 0.060 * heels;
        s.fold += 0.10 * heels;
        s.toes -= 0.045 * heels;
        s.along += 0.035 * heels;
        arm(&mut s.arms[0], deg(66.0, -30.0, 24.0), 0.85 * heels);
        arm(&mut s.arms[1], deg(74.0, 48.0, 40.0), 0.85 * heels);
        // From one rail to the other the body goes up over the board, light for a moment.
        let light = bell(self.turned.0 / 0.34) * hard;
        s.hips += 0.085 * light;
        s.fold -= 0.12 * light;
        // On the tail to wait for the curl.
        s.along -= 0.075 * sea.stall;
        s.side -= 0.10 * sea.stall;
        // Under the roof: seat over the back heel, back knee in, long and low.
        let k = smooth(sea.tube);
        s.hips = mix(s.hips, 0.43 - 0.05 * heavy, k);
        s.fold = mix(s.fold, 0.86, k);
        s.along = mix(s.along, -0.045, k);
        s.shoulders = mix(s.shoulders, 0.98 - 0.25 * toes + 0.25 * heels, k);
        s.pelvis = mix(s.pelvis, 0.62, k);
        arm(&mut s.arms[0], deg(48.0, 44.0, 24.0), k);
        arm(&mut s.arms[1], deg(62.0, 4.0, 30.0), k);
        if let Some((t, meet)) = sea.air {
            // Knees up under the chest off the lip, legs long again to meet the water.
            let up = smooth(t / 0.22);
            let open = smooth(meet) * smooth((t - 0.15) / 0.2);
            let tuck = up * (1.0 - open);
            s.hips = mix(mix(s.hips, 0.42, tuck), 0.70, open);
            s.fold = mix(mix(s.fold, 0.80, tuck), 0.42, open);
            s.arms = [
                deg(82.0 - 10.0 * open, 16.0, 26.0),
                deg(78.0 - 8.0 * open, -10.0, 34.0),
            ];
        }
        let reach = smooth(self.ride.reach);
        if reach > 0.0 {
            s.hips = mix(s.hips, 0.40, 0.7 * reach);
            s.fold = mix(s.fold, 0.95, 0.7 * reach);
            arm(&mut s.arms[0], deg(104.0, -6.0, 22.0), reach);
        }
    }

    fn in_the_air(&self, rig: &SkateRigV2, input: &SkateInput, s: &mut Stance) {
        let deg = |out: f32, ahead: f32, elbow: f32| Arm {
            out: out.to_radians(),
            ahead: ahead.to_radians(),
            elbow: elbow.to_radians(),
        };
        let Some(air) = rig.air else { return };
        let share = air.share();
        // Reach for the ground at the end.
        let open = smooth((share - 0.62) / 0.34);
        let spin = (air.turn_rate.abs() / 6.0).min(1.0);
        s.pelvis = 0.32;
        s.shoulders = 0.52 + 0.075 * air.turn_rate * self.sign();
        if air.spec.pop != 0.0 {
            // Up off the tail first, then the knees come up.
            let tall = 1.0 - smooth((air.t - 0.05) / 0.12);
            let tuck = if self.ride.spins { 0.55 } else { 0.50 };
            s.hips = tuck + (0.90 - tuck) * tall + (0.76 - tuck) * open;
            s.fold = 0.62 - 0.40 * tall - 0.14 * open;
            s.arms = [
                deg(84.0 - 26.0 * open, 6.0, 30.0),
                deg(72.0 - 20.0 * open, -4.0, 40.0),
            ];
        } else {
            let deep = (air.total / 0.9).min(1.0);
            s.hips = 0.72 - 0.20 * deep * (1.0 - open);
            s.fold = 0.40 + 0.28 * deep * (1.0 - open);
            s.arms = [deg(66.0, 10.0, 34.0), deg(60.0, -6.0, 38.0)];
        }
        // Board and hips swing across, the chest stays with the way it goes.
        let across = (rig.slide_yaw.abs() / 1.4).min(1.0);
        s.pelvis += (-0.1 - s.pelvis) * across;
        s.shoulders += (-0.62 - s.shoulders) * across;
        // Arms in to spin, out to stop.
        for a in &mut s.arms {
            let k = spin * (1.0 - open) * 0.7;
            a.out += (0.55 - a.out) * k;
            a.elbow += (1.45 - a.elbow) * k;
        }
        if rig.grab.is_some() || input.grab.is_some() && share < 0.6 {
            let k = smooth(rig.grab_reach);
            s.hips += (0.40 - s.hips) * (0.4 + 0.6 * k);
            s.fold += (0.95 - s.fold) * (0.4 + 0.6 * k);
            // The free hand goes up and out.
            let free = usize::from(!grabs_with_back_hand(rig.grab.or(input.grab)));
            s.arms[free] = deg(98.0, -8.0, 26.0);
        }
    }

    /// Where the eyes want to go (unit).
    fn gaze(&self, input: &SkateInput) -> Vec3 {
        let r = &self.ride;
        if let Some(sea) = self.sea {
            let head = r.board.0 + self.lean * 1.4 * self.scale;
            return (sea.eyes - head).normalize_or(r.nose);
        }
        // Out of a bowl the eyes find the wall below long before the feet do.
        let way = r.land.unwrap_or(r.velocity).normalize_or(r.nose);
        let down = -self.lean;
        let ahead = (way - self.lean * way.dot(self.lean)).normalize_or(r.nose);
        let dip = match r.state {
            // At the board while it turns, then at the ground coming up.
            SkateState::Airborne if r.spins && r.air_t < r.catch_s => 1.3,
            SkateState::Airborne => 0.75,
            _ if input.load => 0.55,
            SkateState::Grinding | SkateState::Manual => 0.42,
            _ => 0.24,
        };
        let lead = Quat::from_axis_angle(r.up, r.turn_rate * 0.13);
        (lead * ahead + down * dip).normalize_or(r.nose)
    }

    /// A foot on the deck: sole middle at `(x, z)` of the board, toes turned
    /// from square by `yaw` to the nose. Returns ankle and turn, world.
    fn on_deck(&self, x: f32, z: f32, yaw: f32) -> (Vec3, Quat) {
        let (at, turn) = (self.ride.board.0, self.ride.deck);
        let e = 0.03;
        // A surfboard is flat where the feet are.
        let flat = 1.0 - self.surf.clamp(0.0, 1.0);
        let deck_top = |x: f32, z: f32| deck_top(x, z) * flat;
        let up = Vec3::new(0.0, 2.0 * e, deck_top(x, z - e) - deck_top(x, z + e)).normalize();
        let toes = Vec3::new(-self.sign() * yaw.cos(), 0.0, yaw.sin());
        let foot = basis(up, toes - up * toes.dot(up));
        let sole = Vec3::new(x, deck_top(0.0, z) + 0.004, z);
        let k = self.scale;
        (
            at + turn * (sole + foot * Vec3::new(0.0, ANKLE * k, -MID_FOOT * k)),
            turn * foot,
        )
    }

    /// Where the feet want to be.
    fn stand(&self) -> [(Vec3, Quat); 2] {
        let r = &self.ride;
        let set = self.set.x.clamp(0.0, 1.0);
        let mix = |a: f32, b: f32, k: f32| a + (b - a) * k;
        let heel = self.sign();
        let p = r.push;
        let step = smooth(p / 0.18) * (1.0 - smooth((p - 0.76) / 0.22));
        // Up the board in the first part of an ollie, back over the bolts to land.
        let slide = self.slide;
        let front_z = mix(mix(0.205, 0.075, set * (1.0 - slide)), 0.17, step);
        let wide = self.surf.clamp(0.0, 1.0);
        let (front_z, back_z) = (front_z + 0.12 * wide, mix(-0.235, -0.335, set) - 0.14 * wide);
        let turned = 0.18 * wide * f32::from(u8::from(self.sea.is_some()));
        let mut feet = [
            self.on_deck(0.0, front_z, mix(mix(0.40, 0.55, set), 1.25, step) + turned),
            self.on_deck(0.0, back_z, mix(-0.04, 0.06, set)),
        ];
        // The pushing foot walks on the ground beside the board.
        if p > 0.0 {
            let speed = r.velocity.length().max(0.5);
            let (front, back) = (0.40, -0.34);
            let on = 0.34;
            let off = (on + (front - back) / speed / 0.95).min(0.66);
            let (z, lift, heel_up) = if p < on {
                let k = p / on;
                (
                    mix(-0.235, front, smooth(k)),
                    0.13 * bell(k),
                    0.35 * bell(k) - 0.25 * smooth((k - 0.6) / 0.4),
                )
            } else if p < off {
                let k = (p - on) / (off - on);
                (
                    mix(front, back, k),
                    0.0,
                    mix(-0.25, 0.0, (k / 0.25).min(1.0)) + 0.75 * smooth((k - 0.55) / 0.45),
                )
            } else {
                let k = smooth((p - off) / (1.0 - off));
                (
                    mix(back, -0.235, k) - 0.22 * bell(k * 0.7),
                    0.16 * bell((p - off) / (1.0 - off)),
                    0.75 * (1.0 - k),
                )
            };
            let away = smooth(p / 0.16) * (1.0 - smooth((p - 0.80) / 0.20));
            let side = r.up.cross(r.nose) * -heel;
            let k = self.scale;
            let toes = (r.nose + side * 0.12).normalize();
            let flat = basis(r.up, toes);
            let foot = flat * Quat::from_rotation_x(heel_up);
            // Pitching up turns about the ball, toes-up about the heel.
            let pivot = Vec3::new(0.0, 0.0, if heel_up > 0.0 { 0.13 } else { -0.055 }) * k;
            let ankle = Vec3::new(0.0, ANKLE * k, 0.0);
            let from_print = flat * pivot + foot * (ankle - pivot);
            let ground = r.board.0 - r.up * (DECK_RIDE_HEIGHT - lift) + side * 0.215 + r.nose * z;
            let there = (ground + from_print, foot);
            feet[1] = (
                feet[1].0.lerp(there.0, away),
                feet[1].1.slerp(there.1, away),
            );
        }
        // Off the board while it flips, back on it at the catch.
        if r.state == SkateState::Airborne && r.spins {
            let hover = basis(r.up, r.nose);
            for (i, foot) in feet.iter_mut().enumerate() {
                let back = i == 1;
                let (leave, meet) = if back {
                    (0.045, r.catch_s - 0.015)
                } else {
                    (0.085, r.catch_s + 0.012)
                };
                let on = 1.0 - smooth((r.air_t - leave) / 0.055)
                    + smooth((r.air_t - meet + MEET_S) / MEET_S);
                let flick = if back {
                    0.0
                } else {
                    bell((r.air_t - 0.075) / 0.20)
                };
                // A kickflip leaves over the heel edge, a heelflip over the toes.
                let out = heel
                    * if r.flips < 0.0 { -1.0 } else { 1.0 }
                    * if r.flips == 0.0 { 0.3 } else { 1.0 };
                let sweep = if back && r.flips != 0.0 {
                    bell((r.air_t - 0.05) / 0.25) * 0.06
                } else {
                    0.0
                };
                let at = Vec3::new(
                    out * 0.13 * flick - heel * sweep,
                    0.165 + 0.035 * flick + if back { 0.035 } else { 0.0 },
                    if back { -0.25 } else { 0.215 + 0.09 * flick },
                );
                let yaw: f32 = if back { 0.05 } else { 0.45 + 0.35 * flick };
                let toes = Vec3::new(-heel * yaw.cos(), 0.0, yaw.sin());
                // Toes hang a little when nothing is under them.
                let turn =
                    hover * basis(Vec3::Y, toes) * Quat::from_rotation_x(0.22 + 0.45 * flick);
                let k = self.scale;
                let ankle =
                    r.board.0 + hover * at + turn * Vec3::new(0.0, ANKLE * k, -MID_FOOT * k);
                *foot = (
                    ankle.lerp(foot.0, on.clamp(0.0, 1.0)),
                    turn.slerp(foot.1, on.clamp(0.0, 1.0)),
                );
            }
        }
        feet
    }

    /// The hand's place on the board: which hand (0 front), wrist and the way
    /// the fingers point, in the board's frame.
    fn grip(&self, grab: SkateGrab) -> (usize, Vec3, Vec3) {
        let toe = -self.sign() * DECK_HALF_WIDTH;
        let hand = usize::from(grabs_with_back_hand(Some(grab)));
        let (edge, out) = match grab {
            SkateGrab::Indy => (
                Vec3::new(toe, 0.0, -0.03),
                Vec3::new(toe.signum(), 0.0, 0.0),
            ),
            SkateGrab::Mute => (Vec3::new(toe, 0.0, 0.07), Vec3::new(toe.signum(), 0.0, 0.0)),
            SkateGrab::Melon => (
                Vec3::new(-toe, 0.0, 0.02),
                Vec3::new(-toe.signum(), 0.0, 0.0),
            ),
            SkateGrab::Stalefish => (
                Vec3::new(-toe, 0.0, -0.06),
                Vec3::new(-toe.signum(), 0.0, 0.0),
            ),
            SkateGrab::Nose => (Vec3::new(0.0, 0.05, 0.40), Vec3::Z),
            SkateGrab::Tail => (Vec3::new(0.0, 0.05, -0.40), Vec3::NEG_Z),
        };
        (
            hand,
            edge + out * 0.035 + Vec3::Y * 0.065,
            (-out * 0.35 - Vec3::Y).normalize(),
        )
    }

    /// The whole body, for a [`BodyDriver`] on the motion skeleton of this size.
    #[must_use]
    pub fn pose(&self) -> Globals {
        if let Some(run) = &self.runout {
            return run.pose();
        }
        let r = &self.ride;
        let mut s = Stance::unpack(self.springs.map(|s| s.x));
        let feet = self.feet();
        let mut g = self.place(&s, &feet);
        for hand in 0..2 {
            let (on, at) = self.touch[hand];
            if on > 0.0 {
                self.trail(&mut g, hand, smooth(on), r.board.0 + at);
            }
        }
        if let Some(grab) = r.grab.filter(|_| r.reach > 0.0) {
            // Bend as far as the hand needs, no further.
            let (hand, wrist, fingers) = self.grip(grab);
            let wrist = r.board.0 + r.board.1 * wrist;
            let arm = self.arm_joints(hand);
            let near = (UPPER_ARM + FOREARM) * self.scale * 0.985;
            let full = s;
            let lean = match grab {
                SkateGrab::Nose => 0.8,
                SkateGrab::Tail => -0.8,
                _ if hand == 0 => -0.10,
                _ => 0.15,
            };
            let bent = |k: f32| {
                let mut s = full;
                s.fold += 0.75 * k;
                s.hips = (full.hips - 0.10 * k).max(0.33);
                s.side += lean * k;
                s
            };
            let short = |g: &Globals| g.pos[arm[0]].distance(wrist) > near;
            if short(&g) {
                let (mut from, mut to) = (0.0, 1.0);
                for _ in 0..7 {
                    let k = (from + to) * 0.5;
                    if short(&self.place(&bent(k), &feet)) {
                        from = k;
                    } else {
                        to = k;
                    }
                }
                s = bent(to * r.reach);
                g = self.place(&s, &feet);
            }
            let goal = g.pos[arm[2]].lerp(wrist, r.reach);
            let out = g.rot[self.joint("Chest")]
                * Vec3::new(
                    if arm[0] == self.joint("LeftArm") {
                        0.8
                    } else {
                        -0.8
                    },
                    0.3,
                    -0.5,
                );
            // From where the elbow is to where a reaching elbow goes.
            let way = (g.pos[arm[2]] - g.pos[arm[0]]).normalize_or(Vec3::NEG_Y);
            let now = g.pos[arm[1]] - g.pos[arm[0]];
            let now = (now - way * now.dot(way)).normalize_or(out);
            limb(&self.skeleton, &mut g, arm, goal, now.lerp(out, r.reach));
            let palm = r.board.1 * fingers;
            let side = if arm[0] == self.joint("LeftArm") {
                Vec3::X
            } else {
                Vec3::NEG_X
            };
            let now = g.rot[arm[2]] * side;
            let bend = Quat::IDENTITY.slerp(
                Quat::from_rotation_arc(now, now.lerp(palm, 0.75).normalize_or(now)),
                r.reach,
            );
            g.rot[arm[2]] = bend * g.rot[arm[2]];
            self.hang(&mut g, arm[2]);
        }
        g
    }

    /// A hand that draws a line in the water: as far as the arm goes without a stretch.
    fn trail(&self, g: &mut Globals, hand: usize, on: f32, water: Vec3) {
        let arm = self.arm_joints(hand);
        let whole = (UPPER_ARM + FOREARM) * self.scale;
        let way = water - g.pos[arm[0]];
        let far = way.length();
        // out of reach it only points there
        let on = on * (1.0 - smooth((far / whole - 1.05) / 0.45));
        let goal = g.pos[arm[0]] + way * (far.clamp(0.35 * whole, 0.95 * whole) / far.max(1e-3));
        let goal = g.pos[arm[2]].lerp(goal, on);
        let along = (g.pos[arm[2]] - g.pos[arm[0]]).normalize_or(Vec3::NEG_Y);
        let elbow = g.pos[arm[1]] - g.pos[arm[0]];
        // it stays behind and above the hand
        let back = g.rot[self.joint("Chest")] * Vec3::new(0.0, 0.25, -1.0);
        let elbow = elbow.lerp(back * 0.2, on);
        let elbow = (elbow - along * elbow.dot(along)).normalize_or(self.lean);
        let turn = g.rot[arm[1]].inverse() * g.rot[arm[2]];
        limb(&self.skeleton, g, arm, goal, elbow);
        g.rot[arm[2]] = g.rot[arm[1]] * turn;
        self.hang(g, arm[2]);
    }

    fn joint(&self, name: &str) -> usize {
        self.skeleton
            .names
            .iter()
            .position(|n| n == name)
            .expect("the motion skeleton has this joint")
    }

    /// Side word of the front (0) or back (1) limb.
    fn word(&self, which: usize) -> &'static str {
        if (which == 0) != self.goofy {
            "Left"
        } else {
            "Right"
        }
    }

    fn arm_joints(&self, which: usize) -> [usize; 3] {
        ["Arm", "ForeArm", "Hand"].map(|j| self.joint(&format!("{}{j}", self.word(which))))
    }

    /// Puts a joint's children where its turn takes them (hands, toes, ends).
    fn hang(&self, g: &mut Globals, from: usize) {
        for j in from + 1..self.skeleton.len() {
            let Some(p) = self.skeleton.parents[j] else {
                continue;
            };
            let mut a = Some(p);
            while let Some(q) = a.filter(|q| *q > from) {
                a = self.skeleton.parents[q];
            }
            if a == Some(from) {
                g.pos[j] = g.pos[p] + g.rot[p] * self.skeleton.offsets[j];
                g.rot[j] = g.rot[p];
            }
        }
    }

    /// Body from the stance's numbers and the feet.
    fn place(&self, s: &Stance, feet: &[(Vec3, Quat); 2]) -> Globals {
        let r = &self.ride;
        let sk = &self.skeleton;
        let (k, sign) = (self.scale, self.sign());
        let mut g = Globals {
            pos: vec![Vec3::ZERO; sk.len()],
            rot: vec![Quat::IDENTITY; sk.len()],
        };
        let nose = (r.nose - self.lean * r.nose.dot(self.lean)).normalize_or(r.nose);
        let toes = self.lean.cross(nose) * -sign;

        // Pelvis over the board, back as far as the trunk leans out.
        let face = toes * s.pelvis.cos() + nose * s.pelvis.sin();
        let tilt = Quat::from_axis_angle(toes, -s.side * sign);
        let pelvis = tilt * basis(self.lean, face) * Quat::from_rotation_x(s.fold * 0.42);
        let middle =
            r.board.0 + r.up * 0.02 + nose * s.along + toes * s.toes - face * (0.20 * s.fold.sin());
        let hips = middle + self.lean * (s.hips * k) + pelvis * Vec3::new(0.0, 0.05 * k, 0.0);
        // A leg gives before it is straight, and takes the hips along.
        let mut hips = hips;
        let legs = ["Leg", "Shin", "Foot"];
        for _ in 0..3 {
            for (which, (ankle, _)) in feet.iter().enumerate() {
                let j = legs.map(|j| self.joint(&format!("{}{j}", self.word(which))));
                let whole = sk.offsets[j[1]].length() + sk.offsets[j[2]].length();
                let way = *ankle - (hips + pelvis * sk.offsets[j[0]]);
                let (far, free, most) = (way.length(), 0.945 * whole, 0.992 * whole);
                if far > free {
                    let room = most - free;
                    let to = free + room * (1.0 - (-(far - free) / room).exp());
                    hips += way * ((far - to) / far);
                }
            }
        }
        g.pos[0] = hips;
        g.rot[0] = pelvis;
        let twist = (s.shoulders - s.pelvis) * sign;
        let breath = 0.012 * (self.clock * 2.4).sin();
        let set = |g: &mut Globals, name: &str, local: Quat| {
            let j = self.joint(name);
            let p = sk.parents[j].expect("a spine joint has a parent");
            g.pos[j] = g.pos[p] + g.rot[p] * sk.offsets[j];
            g.rot[j] = (g.rot[p] * local).normalize();
            j
        };
        for (name, bend, turn) in [
            ("Spine1", 0.18, 0.25),
            ("Spine2", 0.20, 0.35),
            ("Chest", 0.20, 0.40),
        ] {
            let local =
                Quat::from_rotation_y(twist * turn) * Quat::from_rotation_x(s.fold * bend - breath);
            set(&mut g, name, local);
        }
        let chest = g.rot[self.joint("Chest")];

        // The head looks where the ride goes, as far as the neck turns.
        let head = chest
            * Quat::from_rotation_x(-s.fold * 0.5)
            * Quat::from_rotation_y(self.neck[0].x)
            * Quat::from_rotation_x(self.neck[1].x);
        // It tilts to stay level, as far as a neck tilts.
        let level = head.inverse() * (self.lean + r.up * 0.4).normalize_or(r.up);
        let tilt = level.x.atan2(level.y.max(0.0) + 0.35).clamp(-0.6, 0.6);
        let head = head * Quat::from_rotation_z(-tilt);
        for (name, share) in [("Neck1", 0.28), ("Neck2", 0.62), ("Head", 1.0)] {
            let j = set(&mut g, name, Quat::IDENTITY);
            g.rot[j] = chest.slerp(head, share).normalize();
        }
        set(&mut g, "HeadEnd", Quat::IDENTITY);

        // Arms hang from the shoulders, half upright when the trunk is down.
        for (which, arm) in s.arms.iter().enumerate() {
            let word = self.word(which);
            let out = if word == "Left" { 1.0 } else { -1.0 };
            let sway = 0.05 * self.sway(which as f32 * 3.0);
            let (raise, swing) = (
                arm.out + sway,
                arm.ahead + 0.05 * self.sway(5.0 + which as f32),
            );
            let clavicle = Quat::from_rotation_z(out * 0.16 * (raise - 0.4).max(0.0));
            set(&mut g, &format!("{word}Shoulder"), clavicle);
            let [a, b, c] = self.arm_joints(which);
            set(&mut g, &format!("{word}Arm"), Quat::IDENTITY);
            let frame = chest * Quat::from_rotation_x(-s.fold * 0.55);
            let hang = Vec3::new(0.0, -swing.cos(), swing.sin());
            let upper = (Vec3::X * out * raise.sin() + hang * raise.cos()).normalize();
            // The forearm folds forward and a little up.
            let bend_to = Vec3::new(-out * 0.25, 0.25, 1.0);
            let bend_to = (bend_to - upper * bend_to.dot(upper)).normalize();
            let fore = upper * arm.elbow.cos() + bend_to * arm.elbow.sin();
            let elbow = frame * (upper * (UPPER_ARM * k));
            let goal = g.pos[a] + elbow + frame * (fore * (FOREARM * k));
            limb(&self.skeleton, &mut g, [a, b, c], goal, frame * -bend_to);
            let loose = Quat::from_axis_angle(g.rot[b] * Vec3::Z, -out * 0.18);
            g.rot[c] = loose * g.rot[b];
            self.hang(&mut g, c);
        }

        for (which, (ankle, foot)) in feet.iter().enumerate() {
            let word = self.word(which);
            let j = ["Leg", "Shin", "Foot"].map(|j| self.joint(&format!("{word}{j}")));
            g.pos[j[0]] = g.pos[0] + g.rot[0] * sk.offsets[j[0]];
            // Knees go over the toes, a little apart.
            // On a surfboard the back knee drops in behind the front one.
            let apart = match self.sea {
                Some(_) => nose * if which == 0 { 0.18 } else { 0.42 },
                None => nose * if which == 0 { 0.30 } else { -0.22 },
            };
            let out = *foot * Vec3::Z + face * 0.7 + apart;
            limb(&self.skeleton, &mut g, j, *ankle, out);
            // `BodyDriver` keeps the ankle inside human limits.
            g.rot[j[2]] = *foot;
            self.hang(&mut g, j[2]);
        }
        g
    }

    /// Ankles as asked for and as the legs reached them (`m` apart), for tests.
    #[must_use]
    pub fn reach_error(&self) -> f32 {
        if self.runout.is_some() {
            return 0.0;
        }
        let (g, feet) = (self.pose(), self.feet());
        (0..2)
            .map(|i| g.pos[self.joint(&format!("{}Foot", self.word(i)))].distance(feet[i].0))
            .fold(0.0, f32::max)
    }
}

fn grabs_with_back_hand(grab: Option<SkateGrab>) -> bool {
    matches!(
        grab,
        Some(SkateGrab::Indy | SkateGrab::Stalefish | SkateGrab::Tail)
    )
}

/// A Genny person on the board.
#[allow(missing_debug_implementations)]
pub struct SkaterBody {
    driver: BodyDriver,
    pose: BodyPose,
    /// Leg length over that of the motion skeleton, for [`Rider::new`].
    pub scale: f32,
}

impl SkaterBody {
    /// `None` when the person's skeleton misses a needed joint.
    #[must_use]
    pub fn new(person: &Person) -> Option<Self> {
        let sk = own::skeleton();
        let bones = body_bones(person);
        let scale = BodyDriver::new(&sk, &GENNY, bones.clone())?.leg_ratio;
        Some(Self {
            driver: BodyDriver::new(&sk.scaled(scale), &GENNY, bones)?,
            pose: BodyPose::default(),
            scale,
        })
    }

    /// The rider's bones in world space, in the order of `body_bones`.
    pub fn bones(&mut self, rider: &Rider) -> &BodyPose {
        self.driver.copy(&rider.pose(), 0.0, &mut self.pose);
        if rider.ride.reach > 0.0 {
            self.driver
                .copy(&rider.pose(), rider.ride.reach, &mut self.pose);
        }
        &self.pose
    }

    /// How far the ankles of the last pose are bent, left first.
    #[must_use]
    pub fn ankles(&self) -> [Ankle; 2] {
        self.driver.ankles(&self.pose)
    }

    /// The pose for [`Person::pose`], and the skull's place and turn from rest.
    pub fn pose(&mut self, rider: &Rider) -> (PoseSpec, Vec3, Quat) {
        self.bones(rider);
        self.spec(rider.curl())
    }

    /// The same for a body that is off the board, given as joints of the motion skeleton
    /// scaled by [`Self::scale`]: somebody who swims, say.
    pub fn pose_of(&mut self, joints: &Globals, curl: f32) -> (PoseSpec, Vec3, Quat) {
        self.driver.copy(joints, 0.0, &mut self.pose);
        self.spec(curl)
    }

    fn spec(&self, curl: f32) -> (PoseSpec, Vec3, Quat) {
        let mut spec = pose_spec(&self.driver, &self.pose, 0.0);
        curl_fingers(&mut spec, curl);
        let skull = self
            .driver
            .bones
            .iter()
            .position(|b| b.name == "skull")
            .unwrap_or(0);
        (spec, self.pose.pos[skull], self.pose.world[skull])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_people::PersonRecipe;
    use foreplay_physics::skate_v2::{
        FIXED_DT_120HZ, FootStance, SkateEnvironment, SkateField, SkateTrick,
    };

    /// Flips, catches, landings and a fall with the board tumbling: whatever
    /// the deck does, no ankle goes further than an ankle goes.
    #[test]
    fn feet_stay_human_whatever_the_board_does() {
        let env = SkateEnvironment::default();
        let person = Person::new(&PersonRecipe::woman(3, 1.70, 62.0)).expect("a person");
        let mut body = SkaterBody::new(&person).expect("a whole skeleton");
        for trick in [
            SkateTrick::Ollie,
            SkateTrick::Kickflip,
            SkateTrick::Heelflip,
            SkateTrick::Treflip,
        ] {
            for falls in [false, true] {
                let mut rig = SkateRigV2::new(Vec3::Y * 0.11, FootStance::Regular);
                rig.rider_vel = Vec3::Z * 5.0;
                rig.rider_yaw = 0.0;
                let mut rider = Rider::new(&rig, body.scale, false);
                let mut air = 0;
                for i in 0..240 {
                    let input = SkateInput {
                        pop: (i == 30).then_some(trick),
                        strength: 1.0,
                        ..SkateInput::default()
                    };
                    let _ = rig.step_120hz(&input, &env);
                    air += u32::from(rig.state == SkateState::Airborne);
                    let mut seen = rig.clone();
                    if falls && i > 60 {
                        // The board goes tumbling off on its own.
                        let t = (i - 60) as f32 * FIXED_DT_120HZ;
                        seen.board.orientation = Quat::from_rotation_z(9.0 * t)
                            * Quat::from_rotation_x(6.0 * t)
                            * rig.board.orientation;
                    }
                    rider.follow(&seen, &input, FIXED_DT_120HZ);
                    body.bones(&rider);
                    for a in body.ankles() {
                        assert!(a.is_human(), "{trick:?} {falls} step {i}: {a:?}");
                    }
                }
                assert!(air > 20, "{trick:?} leaves the ground");
            }
        }
    }

    /// The board stops at a pad: the feet let go of it, step up and run it out.
    #[test]
    fn a_pad_stops_the_board_not_the_skater() {
        let pad = |z: f32| if z > 0.0 { 0.17 } else { 0.0 };
        let env = SkateEnvironment {
            field: Some(SkateField::new(move |_, z| pad(z))),
            ..SkateEnvironment::default()
        };
        let person = Person::new(&PersonRecipe::man(4, 1.80, 74.0)).expect("a person");
        let mut body = SkaterBody::new(&person).expect("a whole skeleton");
        let mut rig = SkateRigV2::new(Vec3::new(0.0, DECK_RIDE_HEIGHT, -3.0), FootStance::Regular);
        rig.forward = Vec3::Z;
        rig.rider_vel = Vec3::Z * 4.4;
        let mut rider = Rider::new(&rig, body.scale, false).on_floor(move |p| pad(p.z));
        let input = SkateInput::default();
        for i in 0..400 {
            let _ = rig.step_120hz(&input, &env);
            rider.follow(&rig, &input, FIXED_DT_120HZ);
            body.bones(&rider);
            for a in body.ankles() {
                assert!(a.is_human(), "step {i}: {a:?}");
            }
        }
        let run = rider.runout().expect("off the board");
        assert!(run.stands() && run.hips().z > 1.5, "{:?}", run.hips());
        assert!(rig.board.position.z < 0.1, "the board stays behind");
        let up = rider.board().1 * Vec3::Y;
        assert!(up.y.abs() > 0.97, "the board lies flat, not {up}");
    }

    #[test]
    fn pause_and_non_finite_dt_do_not_poison_rider() {
        let env = SkateEnvironment::default();
        let person = Person::new(&PersonRecipe::woman(3, 1.70, 62.0)).expect("a person");
        let mut body = SkaterBody::new(&person).expect("a whole skeleton");
        let mut rig = SkateRigV2::new(Vec3::Y * DECK_RIDE_HEIGHT, FootStance::Regular);
        rig.rider_vel = Vec3::Z * 4.0;
        let mut rider = Rider::new(&rig, body.scale, false);
        let input = SkateInput::default();

        // Simulate pause (dt = 0), tiny/negative dt, and non-finite dt.
        for bad_dt in [0.0, 1e-7, -0.016, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            rider.follow(&rig, &input, bad_dt);
        }
        for _ in 0..30 {
            let _ = rig.step_120hz(&input, &env);
            rider.follow(&rig, &input, FIXED_DT_120HZ);
        }
        let pose = body.bones(&rider);
        assert!(pose.pos.iter().all(|p| p.is_finite()));
        assert!(pose.world.iter().all(|q| q.is_finite()));
        for a in body.ankles() {
            assert!(a.is_human(), "ankle poisoned after pause: {a:?}");
        }
    }
}
