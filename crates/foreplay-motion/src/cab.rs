// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Somebody at the controls of a machine that rocks.
//!
//! The machine says where its seat, pedal, wheel and stick are ([`Controls`]) and, moment by moment,
//! where it is and what it is told to do ([`Ride`]). [`Driver`] does the rest: the seat's spring takes
//! up the bumps, the trunk is pushed about by every start, stop and tilt and holds against it, the
//! head stays level, a foot pushes the pedal, one hand turns the wheel, the other leads the stick, and
//! the eyes go where work is. Bodies come out in the machine's own axes: +X left, +Y up, +Z ahead.
//!
//! What is measured elsewhere: sitting drivers' heads stay nearer to upright than their machine does,
//! and suspended seats are made to swing at 1 to 1.5 times a second. How fast hands and trunk follow,
//! how long the looks are and how far the wheel turns are guesses, judged by eye.

use crate::duo::{Build, Fingers};
use crate::give::Give;
use crate::limbs::{ANKLE, One, Shaft, Trunk};
use crate::skeleton::Globals;
use bevy_math::{Quat, Vec3};
use std::f32::consts::TAU;

/// Hips above what they sit on, and how far behind its middle, for somebody of 1.75 m.
const SEAT: [f32; 2] = [0.095, 0.03];
/// The sole of a winter boot under the foot.
const SOLE: f32 = 0.016;
/// From below the ankle to the ball of the foot.
const BALL: f32 = 0.115;

/// Where a machine wants hands and feet, in its own axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Controls {
    /// Middle of the top of the seat.
    pub seat: Vec3,
    /// Pads for the right and the left foot, and how far each leans back from flat.
    pub pedal: (Vec3, f32),
    pub rest: (Vec3, f32),
    /// How far a pushed pedal goes, radians.
    pub play: f32,
    /// Middle of the steering wheel, how far its top leans ahead, its radius and half its thickness.
    pub helm: Vec3,
    pub leans: f32,
    pub rim: [f32; 2],
    /// Foot of the stick at the right hand, how far up it is held, half its thickness.
    pub stick: Vec3,
    pub held: [f32; 2],
}

/// The machine at one moment.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ride {
    pub at: Vec3,
    pub turn: Quat,
    /// What it is told: ahead, to the left (both -1 to 1), and how far the tool is up (0 to 1).
    pub gas: f32,
    pub steer: f32,
    pub lift: f32,
    /// Two ends of the tool, in the machine's axes: they look at them.
    pub tool: [Vec3; 2],
}

/// Somebody at the controls at one moment.
#[derive(Clone, Debug, Default)]
pub struct Driving {
    /// In the machine's axes, and where those are.
    pub body: Globals,
    pub at: Vec3,
    pub turn: Quat,
    pub fingers: [Fingers; 2],
    /// What each hand (left, right) holds: a place, the way its thumb points, half its thickness.
    pub holds: [(Vec3, Vec3, f32); 2],
    /// The wheel's turn to the left, and the lean of the stick ahead and to the left, radians.
    pub helm: f32,
    pub stick: [f32; 2],
    /// How far the pedal is down, 0 to 1.
    pub gas: f32,
    /// The seat above its middle and ahead of it, metres.
    pub seat: [f32; 2],
}

/// Something heavy on a spring that somebody holds still.
#[derive(Clone, Copy, Debug, Default)]
struct Sway {
    is: Vec3,
    goes: Vec3,
}

impl Sway {
    /// Towards `to`; `swings` a second, `damped` 1 does not swing back.
    fn step(&mut self, to: Vec3, swings: f32, damped: f32, dt: f32) -> Vec3 {
        let w = TAU * swings;
        let steps = (dt * 120.0).ceil().max(1.0);
        let h = dt / steps;
        for _ in 0..steps as usize {
            self.goes = (self.goes + (to - self.is) * (w * w * h)) / (1.0 + 2.0 * damped * w * h);
            self.is += self.goes * h;
        }
        self.is
    }
}

pub struct Driver {
    one: One,
    give: Option<Give>,
    controls: Controls,
    seed: u32,
    time: f32,
    was: Option<(Vec3, Vec3)>,
    /// Push of the machine on whoever sits in it, m/s².
    push: Sway,
    seat: Sway,
    lean: Sway,
    /// The wheel, the pedal and the stick.
    works: Sway,
    lift: f32,
    raise: Sway,
    eyes: Sway,
    /// What they look at (0 the way, 1 and 2 the ends of the tool), and for how much longer.
    sees: (usize, f32),
    roll: [f32; 2],
}

impl std::fmt::Debug for Driver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Driver").field("time", &self.time).finish_non_exhaustive()
    }
}

impl Driver {
    #[must_use]
    pub fn new(build: Build, controls: Controls, seed: u32) -> Self {
        let mut one = One::new(build);
        one.calm = true;
        Self {
            give: Give::new(&one.build.sk),
            one,
            controls,
            seed: seed.wrapping_mul(0x9E37_79B9) | 1,
            time: 0.0,
            was: None,
            push: Sway::default(),
            seat: Sway::default(),
            lean: Sway::default(),
            works: Sway::default(),
            lift: 0.0,
            raise: Sway::default(),
            eyes: Sway { is: Vec3::new(0.0, 1.0, 8.0), goes: Vec3::ZERO },
            sees: (0, 1.5),
            roll: [0.0; 2],
        }
    }

    #[must_use]
    pub fn build(&self) -> &Build {
        &self.one.build
    }

    fn dice(&mut self) -> f32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        (self.seed >> 8) as f32 / 16_777_216.0
    }

    /// Where hips, head and hands go, `dt` seconds later.
    pub fn step(&mut self, dt: f32, ride: &Ride, now: &mut Driving) {
        let dt = dt.clamp(1e-4, 0.1);
        self.time += dt;
        let (c, k) = (self.controls, self.one.build.size);
        let into = ride.turn.inverse();

        // What the machine does to them: its speed's change where they sit, and its tilt.
        let sits = ride.at + ride.turn * c.seat;
        let mut push = Vec3::ZERO;
        let mut speed = Vec3::ZERO;
        if let Some((at, before)) = self.was {
            speed = (sits - at) / dt;
            // somebody who is put elsewhere does not feel it
            if speed.length() < 30.0 {
                push = ((speed - before) / dt).clamp_length_max(12.0);
            } else {
                speed = Vec3::ZERO;
            }
        }
        self.was = Some((sits, speed));
        let push = self.push.step(push, 3.0, 1.0, dt);
        // The seat gives where the machine jolts, 1.3 times a second.
        let sinks = -push.y / (TAU * 1.3).powi(2);
        let sinks = self.seat.step(Vec3::Y * sinks, 1.3, 0.45, dt).y.clamp(-0.035, 0.035);
        // Short people have it further ahead.
        now.seat = [sinks, (0.45 * (1.0 - k)).clamp(-0.05, 0.08)];
        // The trunk is left behind by what pushes, and holds itself between the machine's up and the true one.
        let up = into * (Vec3::Y * 9.81 + Vec3::new(push.x, 0.0, push.z) * -0.35).normalize();
        let lean = self.lean.step(Vec3::new(up.z.atan2(up.y), up.x.atan2(up.y), 0.0) * 0.6, 1.1, 0.55, dt);

        // What hands and foot are told, at the pace of hands and feet.
        let works = self.works.step(Vec3::new(ride.steer.clamp(-1.0, 1.0) * 0.62, ride.gas.abs().min(1.0), 0.0), 1.2, 1.0, dt);
        (now.helm, now.gas) = (works.x, works.y.clamp(0.0, 1.0));
        let raising = (ride.lift - self.lift) / dt;
        self.lift = ride.lift;
        let raise = self.raise.step(Vec3::new((-0.45 * raising).clamp(-0.26, 0.26), 0.02 * (0.7 * self.time).sin(), 0.0), 2.2, 0.9, dt);
        now.stick = [raise.x, raise.y];

        // Hips and trunk, still in the machine's axes.
        let breath = (TAU * 0.26 * self.time).sin();
        let j = self.one.joints;
        let mut rot = vec![Quat::IDENTITY; self.one.build.sk.names.len()];
        // Backs lie against the seat: hips tipped back, the rest nearly upright.
        let bend = Vec3::new(lean.x, -lean.y, -0.10 * works.x + 0.02 * raise.x);
        for ((i, share), own) in j.trunk.into_iter().zip([0.30, 0.22, 0.24, 0.24]).zip([-0.10, 0.04, 0.04, 0.02]) {
            let v = bend * share;
            rot[i] = Quat::from_rotation_y(v.z) * Quat::from_rotation_z(v.y) * Quat::from_rotation_x(v.x + own);
        }
        rot[j.trunk[3]] *= Quat::from_rotation_x(-0.010 * breath);
        rot[j.trunk[0]] = ride.turn * rot[j.trunk[0]];
        let hips = c.seat + Vec3::new(0.0, SEAT[0] * k + now.seat[0], now.seat[1] - SEAT[1] * k);
        let g = &mut now.body;
        self.one.build.sk.fk(ride.at + ride.turn * hips, &rot, g);

        // Feet: the right one turns with the pedal about its heel.
        let out = |p: Vec3| ride.at + ride.turn * p;
        for (n, leg) in j.legs.iter().enumerate() {
            let side = [1.0, -1.0][n];
            let ((pad, leans), gas) = [(c.rest, 0.0), (c.pedal, now.gas)][n];
            let lies = Quat::from_rotation_y(0.06 * side) * Quat::from_rotation_x(-(leans - c.play * gas));
            let heel = pad - Quat::from_rotation_x(-leans) * Vec3::Z * (BALL + 0.05) * k;
            let ankle = heel + lies * Vec3::new(0.0, ANKLE * k + SOLE, 0.05 * k);
            let knee = Vec3::new(0.30 * side + 0.05 * lean.y, 1.0, 0.25);
            self.one.limb(*leg, out(ankle), ride.turn * knee, Vec3::NEG_Y, Vec3::Z, g);
            self.one.set(leg[2], ride.turn * lies, g);
        }
        if let Some(give) = &mut self.give {
            give.step(&self.one.build.sk, dt, [0.0; 2], g);
        }

        // Eyes: mostly the way ahead, into the turn, and every few seconds an end of the tool.
        self.sees.1 -= dt;
        if self.sees.1 <= 0.0 {
            let (long, d) = (self.dice(), self.dice());
            // the end they turn to comes first
            let near = if ride.steer.abs() > 0.1 { usize::from(ride.steer < 0.0) } else { usize::from(d < 0.5) };
            self.sees = if self.sees.0 == 0 { (1 + near, 0.7 + 0.8 * long) } else { (0, 1.6 + 2.6 * long) };
        }
        let sees = match self.sees.0 {
            0 if ride.gas < -0.1 => Vec3::new(-2.2, 1.35, 1.6),
            0 => Vec3::new(4.0 * now.helm, 0.4, 7.0),
            n => ride.tool[n - 1],
        };
        let from = c.seat + Vec3::Y * 0.75;
        let sees = self.eyes.step(from + (sees - from).normalize() * 4.0, 1.7, 1.0, dt);
        // The neck takes up most of the machine's tilt.
        let level = ride.turn * Quat::from_rotation_arc(Vec3::Y, (Vec3::Y * 0.25 + into * Vec3::Y * 0.75).normalize());
        self.one.look(level, &Trunk { look: Vec3::splat(0.9), ..Trunk::default() }, out(sees), g);
        for n in j.neck {
            self.one.eased(n, g);
        }

        // Left hand on the wheel at ten o'clock, right hand round the stick.
        let helm = Quat::from_rotation_x(c.leans) * Quat::from_rotation_z(-now.helm);
        let (s, o) = 1.08f32.sin_cos();
        let stick = Quat::from_rotation_x(now.stick[0]) * Quat::from_rotation_z(-now.stick[1]);
        now.holds = [
            (c.helm + helm * Vec3::new(s, o, 0.0) * c.rim[0], helm * Vec3::new(-o, s, 0.0), c.rim[1]),
            (c.stick + stick * Vec3::Y * c.held[0], stick * Vec3::Y, c.held[1]),
        ];
        let mut room = Globals::default();
        for hand in 0..2 {
            let side = [1.0, -1.0][hand];
            let (at, thumb, radius) = now.holds[hand];
            let (at, thumb) = (out(at), ride.turn * thumb);
            let shoulder = g.pos[j.arms[hand][1]];
            // elbows low and a little out, the right one on its rest
            let elbow = shoulder.lerp(at, 0.42) + ride.turn * Vec3::new(0.10 * side, -0.17, -0.03) * k;
            let pole = (elbow - shoulder.lerp(at, 0.5)).normalize_or(Vec3::NEG_Y);
            let aim = self.one.grasp(dt, hand, Shaft { at, thumb, radius }, (elbow, pole), (&mut self.roll[hand], (-1.0, 1.0)), g, &mut room);
            self.one.arm_along(hand, &[(aim, 1.0)], g);
        }
        now.fingers = [0.72, 0.78].map(|curl| Fingers { curl, ..Fingers::default() });

        // Back into the machine's axes.
        for p in &mut g.pos {
            *p = into * (*p - ride.at);
        }
        for q in &mut g.rot {
            *q = into * *q;
        }
        (now.at, now.turn) = (ride.at, ride.turn);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn controls() -> Controls {
        Controls {
            seat: Vec3::new(0.0, 0.870, -0.05),
            pedal: (Vec3::new(-0.13, 0.700, 0.700), 0.70),
            rest: (Vec3::new(0.155, 0.675, 0.690), 0.50),
            play: 0.20,
            helm: Vec3::new(0.0, 1.180, 0.385),
            leans: 1.0,
            rim: [0.158, 0.0135],
            stick: Vec3::new(-0.315, 1.085, 0.225),
            held: [0.085, 0.017],
        }
    }

    /// Drives over a bumpy place, turns, raises the tool and stops; `see` gets every moment.
    fn drive(height: f32, rate: f32, mut see: impl FnMut(f32, &Driver, &Driving)) {
        let mut d = Driver::new(Build::plain(height), controls(), 5);
        let mut now = Driving::default();
        let (mut at, mut v, mut yaw) = (Vec3::ZERO, 0.0f32, 0.0f32);
        for n in 0..(12.0 * rate) as usize {
            let (t, dt) = (n as f32 / rate, 1.0 / rate);
            let gas = if (0.5..8.0).contains(&t) { 0.9 } else { 0.0 };
            let steer = if (3.0..5.0).contains(&t) { 1.0 } else if t > 5.0 { -0.4 } else { 0.0 };
            v += (gas * 4.6 - v) * (dt * 1.1);
            yaw += steer * dt * 0.6;
            at += Quat::from_rotation_y(yaw) * Vec3::Z * v * dt;
            at.y = 0.06 * (at.z * 1.7).sin();
            let turn = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(-0.09 * (at.z * 1.7).cos()) * Quat::from_rotation_z(0.07 * at.x.sin());
            let lift = if t > 6.0 { ((t - 6.0) * 1.5).min(1.0) } else { 0.0 };
            d.step(dt, &Ride { at, turn, gas, steer, lift, tool: [Vec3::new(1.1, 0.7, 1.8), Vec3::new(-1.1, 0.7, 1.8)] }, &mut now);
            see(t, &d, &now);
        }
    }

    #[test]
    fn hands_stay_on_wheel_and_stick_and_feet_on_the_pads() {
        for height in [1.62, 1.75, 1.88] {
            let mut worst = [0.0f32; 4];
            drive(height, 60.0, |t, d, now| {
                if t < 0.5 {
                    return;
                }
                let j = &d.one.joints;
                for hand in 0..2 {
                    let (at, thumb, r) = now.holds[hand];
                    let p = &d.one.build.palms[hand];
                    let w = j.arms[hand][3];
                    let palm = now.body.pos[w] + now.body.rot[w] * p.at;
                    let off = (palm - at).reject_from_normalized(thumb).length() - r;
                    worst[hand] = worst[hand].max(off.abs()).max((palm - at).dot(thumb).abs());
                }
                for (n, leg) in j.legs.iter().enumerate() {
                    let (pad, _) = [d.controls.rest, d.controls.pedal][n];
                    let k = d.one.build.size;
                    let ball = now.body.pos[leg[2]] + now.body.rot[leg[2]] * Vec3::new(0.0, -ANKLE * k - SOLE, BALL * k);
                    worst[2 + n] = worst[2 + n].max(ball.distance(pad));
                }
            });
            println!("{height}: {worst:?}");
            assert!(worst[0] < 0.02 && worst[1] < 0.02 && worst[2] < 0.03 && worst[3] < 0.05, "{height}: {worst:?}");
        }
    }

    #[test]
    fn nothing_jumps_and_they_fit_under_the_roof() {
        let mut last: Option<Driving> = None;
        let (mut fast, mut top, mut swing) = (0.0f32, 0.0f32, [0.0f32; 2]);
        let (mut knee, mut nods) = (0.0f32, (f32::MAX, f32::MIN));
        drive(1.80, 60.0, |t, d, now| {
            let head = d.one.joints.neck[2];
            top = top.max(now.body.pos[head].y + 0.20 * d.one.build.size);
            for l in d.one.joints.legs {
                knee = knee.max(now.body.pos[l[1]].y);
            }
            let chest = now.body.rot[d.one.joints.trunk[3]] * Vec3::Y;
            nods = (nods.0.min(chest.z), nods.1.max(chest.z));
            if let Some(was) = last.as_ref().filter(|_| t > 0.5) {
                for (n, (a, b)) in was.body.rot.iter().zip(&now.body.rot).enumerate() {
                    let w = a.angle_between(*b) * 60.0;
                    if w > fast {
                        (fast, swing) = (w, [t, n as f32]);
                    }
                }
            }
            last = Some(now.clone());
        });
        println!("{fast} rad/s at {swing:?}, top {top}, knees {knee}, chest {nods:?}");
        assert!(fast < 6.0, "{fast} rad/s at {swing:?}");
        assert!(top < 1.885, "{top}");
        assert!(nods.1 - nods.0 > 0.03 && nods.1 - nods.0 < 0.5, "{nods:?}");
    }

    #[test]
    fn who_stands_still_is_calm() {
        let mut d = Driver::new(Build::plain(1.75), controls(), 9);
        let mut now = Driving::default();
        let chest = d.one.joints.trunk[3];
        let mut path = vec![];
        for _ in 0..600 {
            d.step(1.0 / 60.0, &Ride { turn: Quat::IDENTITY, tool: [Vec3::new(1.0, 0.6, 1.8); 2], ..Ride::default() }, &mut now);
            path.push(now.body.pos[chest]);
        }
        let far = path[300..].iter().map(|p| p.distance(path[599])).fold(0.0, f32::max);
        assert!(far < 0.004, "{far}");
    }
}
