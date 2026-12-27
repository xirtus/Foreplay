// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Somebody on ice skates.
//!
//! A blade that is on the ice glides along itself and never sideways, and
//! that alone makes the stride: whoever wants to go faster turns the blade
//! out, and as the body goes on straight the foot is left behind to the side,
//! which is the push. The faster they are, the less it has to be turned out.
//! In a curve they lean into it and cross the outer foot over the inner one.
//! Only a hockey stop goes sideways, and throws up snow.
//! [`crate::hockey`] plays on it. On wheels ([`Runners`]) the stride is the
//! same, but nothing scrapes: one foot drags behind the other to stop.

use crate::give::Give;
use crate::duo::{Build, Fingers};
use crate::limbs::{One, Trunk};
use crate::own::{Style, Upper, smooth};
use crate::skeleton::{Globals, wrap_pi};
use crate::strides::{ANKLE, Carriage, Sole};
use bevy_math::{EulerRot, Quat, Vec3};
use std::f32::consts::TAU;

/// From the ice up to the sole of the boot.
pub const BLADE: f32 = 0.062;
const GRAVITY: f32 = 9.81;
/// How far ahead a blade aims, seconds.
const AHEAD: f32 = 0.12;

/// Where one foot is in the stride, from under the body: out to its side,
/// ahead, up. It glides, is pushed out and back, and folds up behind on its way
/// home. Read joint by joint from film of a real player at 7 to 8 m/s: one
/// stride there takes 1.05 s, the foot lands 0.23 leg lengths ahead of the
/// hips, leaves the ice 0.61 out to the side, and trails 0.55 behind.
const TRACK: [(f32, Vec3); 12] = [
    (0.00, Vec3::new(0.03, 0.0, 0.05)),
    (0.10, Vec3::new(0.05, 0.0, 0.08)),
    (0.26, Vec3::new(0.12, 0.0, 0.02)),
    (0.40, Vec3::new(0.21, 0.0, -0.03)),
    (0.50, Vec3::new(0.32, 0.0, -0.08)),
    (0.57, Vec3::new(0.43, 0.0, -0.19)),
    (0.63, Vec3::new(0.52, 0.0, -0.36)),
    (0.69, Vec3::new(0.47, 0.06, -0.56)),
    (0.76, Vec3::new(0.36, 0.12, -0.58)),
    (0.84, Vec3::new(0.21, 0.13, -0.41)),
    (0.92, Vec3::new(0.08, 0.09, -0.13)),
    (1.00, Vec3::new(0.03, 0.0, 0.05)),
];
/// When the feet of a crossover are where [`OVER`] and [`UNDER`] have them.
const CROSS: [f32; 9] = [0.00, 0.20, 0.39, 0.53, 0.63, 0.73, 0.85, 0.94, 1.00];
/// The same in a curve: the outer foot crosses over, the inner one pushes
/// under the body.
const OVER: [Vec3; 9] = [
    Vec3::new(-0.20, 0.0, 0.16),
    Vec3::new(-0.13, 0.0, 0.11),
    Vec3::new(0.02, 0.0, 0.03),
    Vec3::new(0.20, 0.0, -0.10),
    Vec3::new(0.34, 0.0, -0.22),
    Vec3::new(0.34, 0.09, -0.22),
    Vec3::new(0.18, 0.13, 0.02),
    Vec3::new(-0.08, 0.08, 0.17),
    Vec3::new(-0.20, 0.0, 0.16),
];
const UNDER: [Vec3; 9] = [
    Vec3::new(0.14, 0.0, 0.06),
    Vec3::new(0.12, 0.0, 0.05),
    Vec3::new(0.04, 0.0, 0.00),
    Vec3::new(-0.12, 0.0, -0.13),
    Vec3::new(-0.24, 0.0, -0.27),
    Vec3::new(-0.21, 0.08, -0.36),
    Vec3::new(-0.02, 0.09, -0.26),
    Vec3::new(0.11, 0.05, -0.02),
    Vec3::new(0.14, 0.0, 0.06),
];
/// A foot leaves the ice at this share of its stride.
const OFF: f32 = 0.63;

/// Through the places that a foot goes to, `n` of them from 0 to 1, without a
/// corner: when it is at each, and where.
fn track(p: f32, n: usize, t: impl Fn(usize) -> f32, of: impl Fn(usize) -> Vec3) -> Vec3 {
    let (p, last) = (p.rem_euclid(1.0), n - 1);
    let i = (1..last).find(|i| t(*i) > p).unwrap_or(last);
    let slope = |i: usize| {
        let (a, b) = (if i == 0 { last - 1 } else { i - 1 }, if i == last { 1 } else { i + 1 });
        let (ta, tb) = (if i == 0 { t(a) - 1.0 } else { t(a) }, if i == last { 1.0 + t(1) } else { t(b) });
        (of(b) - of(a)) / (tb - ta)
    };
    let takes = t(i) - t(i - 1);
    let x = (p - t(i - 1)) / takes;
    let mut at = crate::strides::hermite(of(i - 1), slope(i - 1), of(i), slope(i), x, takes);
    at.y = if p < OFF { 0.0 } else { at.y.max(0.0) };
    at
}

/// What they skate on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Runners {
    /// Steel, on ice.
    #[default]
    Blades,
    /// Four wheels in a row, on asphalt or a smooth floor.
    Inline,
    /// Two and two wheels: roller skates.
    Quads,
}

impl Runners {
    /// From the ground up to the sole of the boot, for somebody of 1.75 m.
    #[must_use]
    pub fn stand(self) -> f32 {
        match self {
            Self::Blades => BLADE,
            Self::Inline => 0.098,
            Self::Quads => 0.090,
        }
    }

    /// How far ahead of the ankle's middle what touches the ground ends: the
    /// axle of the front wheels, or where steel turns up.
    fn front(self) -> f32 {
        match self {
            Self::Blades => 0.11,
            Self::Inline => 0.158,
            Self::Quads => 0.115,
        }
    }

    #[must_use]
    pub fn wheels(self) -> bool {
        self != Self::Blades
    }

    /// The hardest stop, m/s². Wheels do not scrape sideways as steel does:
    /// one foot drags behind the other. Half of 335 skaters on a trail took
    /// 9.6 m or less to stop and one in seven 4.6 m, from about 4.4 m/s
    /// (Pernia, Florida Department of Transportation): 1.0 and 2.1 m/s².
    fn halts(self) -> f32 {
        if self.wheels() { 2.1 } else { 7.7 }
    }
}

/// One skate.
#[derive(Clone, Copy, Debug)]
pub struct Edge {
    /// The middle of the blade.
    pub at: Vec3,
    /// The way the blade points.
    pub yaw: f32,
    /// How far it leans over to the left.
    pub roll: f32,
    /// The heel comes up over the toe.
    pub pitch: f32,
    pub on: bool,
    /// How fast it scrapes sideways: snow, or wheels that drag.
    pub scrape: f32,
    pub runners: Runners,
}

impl Edge {
    /// Where the skate is, for somebody `size` times 1.75 m: the middle of
    /// the blade as it lies flat, and its turn. Y is up out of the ice and Z
    /// to the toes; the sole of the boot is
    /// [`Runners::stand`] above.
    #[must_use]
    pub fn frame(&self, size: f32) -> (Vec3, Quat) {
        let flat = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_z(self.roll);
        let turn = flat * Quat::from_rotation_x(self.pitch);
        // Pitched, it stands on the front of the blade.
        let front = Vec3::new(0.0, 0.0, self.runners.front() * size);
        (self.at + flat * front - turn * front, turn)
    }

    /// The skate on a foot that may be turned any way.
    pub(crate) fn under(ankle: Vec3, foot: Quat, size: f32, runners: Runners) -> Self {
        let (yaw, roll, pitch) = foot.to_euler(EulerRot::YZX);
        let edge = Self { at: Vec3::ZERO, yaw, roll, pitch, on: false, scrape: 0.0, runners };
        let at = ankle - foot * Vec3::new(0.0, ANKLE * size + runners.stand(), -0.035 * size);
        Self { at: at - edge.frame(size).0, ..edge }
    }
}

/// Somebody's legs on the ice, and all that rests on them.
#[derive(Clone)]
pub(crate) struct Skates {
    size: f32,
    /// On the ice, below what would fall straight down.
    pub(crate) at: Vec3,
    pub(crate) velocity: Vec3,
    pub(crate) yaw: f32,
    pub(crate) style: Style,
    pub(crate) gaze: Vec3,
    /// More bend of the trunk: bow, lean to the left, turn to the left.
    pub(crate) bend: Vec3,
    /// The side a stick is on: 1 left, -1 right, 0 without one.
    pub(crate) stick: f32,
    pub(crate) low: f32,
    /// Feet apart for a shot instead of a stride: how much, and which foot
    /// is ahead.
    pub(crate) brace: (f32, usize),
    /// How much each arm is free to swing along with the legs.
    pub(crate) pump: [f32; 2],
    /// Weight ahead (1) or back (-1) over braced feet.
    pub(crate) shift: f32,
    edges: [Edge; 2],
    /// Set anew when the body turned away over it: how far each foot is in
    /// that step, 0 to 1.
    step: [f32; 2],
    phase: f32,
    effort: f32,
    /// Crossing over: to the left, or to the right below 0.
    cross: f32,
    /// How much of a hockey stop, and to which side.
    stop: f32,
    side: f32,
    /// The way they go; the way they face when they stand.
    heading: f32,
    lean: Vec3,
    braced: f32,
    height: f32,
    /// How fast the hips come up.
    sink: f32,
    eyes: Vec3,
    clock: f32,
    was: Vec3,
    turned: f32,
    spun: f32,
    /// How fast they turn at most.
    pub(crate) nimble: f32,
    /// Waist, back and neck of whoever stands on them; `None` until they are first shown.
    give: Option<Give>,
}

impl Skates {
    /// Below this speed they may go sideways and backwards.
    pub(crate) const SHUFFLE: f32 = 1.3;

    pub(crate) fn new(at: Vec3, yaw: f32, size: f32) -> Self {
        let q = Quat::from_rotation_y(yaw);
        let edges = [1.0, -1.0].map(|s| Edge { at: at + q * Vec3::X * (0.12 * s * size), yaw: yaw + 0.10 * s, roll: 0.0, pitch: 0.0, on: true, scrape: 0.0, runners: Runners::Blades });
        Self {
            size,
            at,
            velocity: Vec3::ZERO,
            yaw,
            style: Style::default(),
            gaze: at + q * Vec3::Z * 4.0 + Vec3::Y,
            bend: Vec3::ZERO,
            stick: 0.0,
            low: 0.0,
            brace: (0.0, 0),
            pump: [0.0; 2],
            shift: 0.0,
            edges,
            step: [0.0; 2],
            phase: 0.1,
            effort: 0.0,
            cross: 0.0,
            stop: 0.0,
            side: 1.0,
            heading: yaw,
            lean: Vec3::ZERO,
            braced: 0.0,
            height: 0.86 * size,
            sink: 0.0,
            eyes: q * Vec3::Z * 4.0 + Vec3::Y,
            clock: 0.0,
            give: None,
            was: Vec3::ZERO,
            turned: 0.0,
            spun: 0.0,
            nimble: 6.0,
        }
    }

    /// Set aside, feet and all.
    pub(crate) fn shift_by(&mut self, by: Vec3) {
        self.at += by;
        for e in &mut self.edges {
            e.at += by;
        }
    }

    /// How far ahead a free arm is in its swing: 0 behind, 1 ahead.
    pub(crate) fn pumped(&self, arm: usize) -> f32 {
        0.5 - 0.5 * (TAU * (self.phase + 0.5 * arm as f32 - 0.11)).cos()
    }

    /// How hard they push, 0 to 1.
    pub(crate) fn pushes(&self) -> f32 {
        smooth(self.effort)
    }

    /// Changes what is under the boots.
    pub(crate) fn put_on(&mut self, runners: Runners) {
        for e in &mut self.edges {
            e.runners = runners;
        }
    }

    pub(crate) fn runners(&self) -> Runners {
        self.edges[0].runners
    }

    pub(crate) fn edges(&self) -> [Edge; 2] {
        self.edges
    }

    /// How fast the way they go turns, radians a second.
    pub(crate) fn turning(&self) -> f32 {
        self.turned
    }

    /// What pushes them, in the way they face: to the left and ahead, as a
    /// share of their weight.
    pub(crate) fn leans(&self) -> Vec3 {
        Quat::from_rotation_y(-self.yaw) * self.lean
    }

    /// How fast the body turns.
    pub(crate) fn spin(&self) -> f32 {
        self.spun
    }

    /// They are in a hockey stop.
    #[cfg(test)]
    pub(crate) fn stops(&self) -> bool {
        self.stop > 0.05
    }

    /// Goes on for `dt`, towards the velocity `wish`; `face` is the way to
    /// look when they stand.
    pub(crate) fn step(&mut self, dt: f32, wish: Vec3, face: Option<f32>) {
        self.clock += dt;
        let wish = wish.with_y(0.0);
        let (fast, want) = (self.velocity.length(), wish.length());
        if fast > 0.25 {
            self.heading = self.velocity.x.atan2(self.velocity.z);
        } else if want > 0.15 && self.stop < 0.02 {
            // Who stands goes off where they face, and turns there first.
            self.heading = self.yaw;
        }
        let to = if want > 0.15 { wish.x.atan2(wish.z) } else { self.heading };
        let off = wrap_pi(to - self.heading);
        let ahead = Quat::from_rotation_y(self.heading) * Vec3::Z;
        // Who wants to stand, or to go back, stops first.
        let wheels = self.runners().wheels();
        let shuffles = want > 0.1 && want < Self::SHUFFLE && fast < Self::SHUFFLE + 0.2 && face.is_some();
        let halt = (want < 0.15 || (off.abs() > 2.0 && fast > 0.25)) && self.brace.0 < 0.5 && !shuffles;
        let hard = halt && fast > 1.0 && (self.stop > 0.0 || fast > 2.4);
        if hard && self.stop <= 0.02 {
            self.side = if off.abs() > 0.3 { off.signum() } else if self.cross < 0.0 { -1.0 } else { 1.0 };
        }
        let goal = if hard { 1.0 } else { 0.0 };
        let quick = if wheels { 0.45 } else { 0.22 };
        self.stop += (goal - self.stop).clamp(-dt / 0.40, dt / quick);
        let mut pushes = 0.0;
        let mut turned = 0.0;
        if shuffles {
            self.velocity += (wish - self.velocity).clamp_length_max(1.8 * dt);
        } else if halt {
            // The last bit is slow; wheels just drag until they stand.
            let last = if wheels { 1.0 } else { 0.25 + 0.75 * smooth(fast / 1.6) };
            let slow = 0.9 + (self.runners().halts() - 0.9) * smooth(self.stop) * last;
            self.velocity = ahead * (fast - slow * dt).max(0.0);
        } else {
            let along = want * off.cos().max(0.0);
            // Blades push the way one faces, not sideways.
            let faces = if fast > 0.25 { 1.0 - 0.95 * smooth((wrap_pi(self.yaw - self.heading).abs() - 0.5) / 0.7) } else { 1.0 };
            let push = 3.4 * (1.0 - fast / 9.8).max(0.0) * (0.35 + 0.65 * self.effort) * faces;
            let gain = if self.brace.0 > 0.5 { -0.12 } else { ((along - fast) * 2.0).clamp(-1.6, push) };
            pushes = if along > fast - 0.35 && want > 0.8 { 1.0 } else { 0.0 };
            // A curve is as tight as edges hold.
            let most = (5.6 / fast.max(0.6)).min(self.nimble.min(3.4));
            turned = (off * 2.8).clamp(-most, most) * (1.0 - self.brace.0);
            let way = Quat::from_rotation_y(turned * dt) * if fast > 0.25 { ahead } else { Quat::from_rotation_y(self.yaw) * Vec3::Z };
            let next = way * (fast + gain * dt).max(0.0);
            self.velocity = if fast > 0.25 { next } else { self.velocity + (next - self.velocity).clamp_length_max(5.0 * dt) };
        }
        self.turned = turned;
        self.at += self.velocity * dt;
        if self.brace.0 > 0.5 {
            pushes = 0.0;
        }
        self.effort += (pushes - self.effort).clamp(-dt / 0.45, dt / 0.35);
        self.braced += (self.brace.0 - self.braced).clamp(-dt / 0.30, dt / 0.30);
        let side = if fast * turned.abs() > 1.6 && fast > 1.8 { turned.signum() } else { 0.0 };
        self.cross += (side - self.cross).clamp(-dt / 0.45, dt / 0.45);
        // They face where they go, but in a stop across it.
        let still = smooth((0.9 - fast) / 0.6);
        let across = if wheels { 0.20 } else { 1.30 };
        let faces = self.heading + across * self.side * smooth(self.stop);
        let faces = faces + wrap_pi(face.filter(|_| want < 0.15 || self.brace.0 > 0.5 || shuffles).unwrap_or(to) - faces) * if shuffles { 1.0 } else { still.max(self.braced * 0.7) };
        // Hips only turn so far from blades that glide on.
        let most = if shuffles { 4.0 } else { 0.65 + 0.8 * smooth(self.stop) + 3.0 * still };
        let faces = self.heading + wrap_pi(faces - self.heading).clamp(-most, most);
        let rate = (wrap_pi(faces - self.yaw) * 9.0).clamp(-self.nimble, self.nimble);
        self.spun = rate;
        self.yaw = wrap_pi(self.yaw + rate * dt);
        let gain = ((self.velocity - self.was) / dt.max(1e-4)).clamp_length_max(9.0);
        self.was = self.velocity;
        self.lean += (gain / GRAVITY - self.lean) * (1.0 - (-7.0 * dt).exp());
        self.phase = (self.phase + smooth(self.effort) * dt / (1.29 - 0.032 * fast)).rem_euclid(1.0);
        for k in 0..2 {
            self.glide(k, dt, still);
        }
        let eyes = self.gaze - self.at;
        self.eyes += (eyes - self.eyes) * (1.0 - (-9.0 * dt).exp());
    }

    /// Where a foot belongs `after` seconds from now, over the ice.
    fn place(&self, k: usize, after: f32) -> Vec3 {
        let s = if k == 0 { 1.0 } else { -1.0 };
        let fast = self.velocity.length();
        let e = smooth(self.effort);
        let p = self.phase + 0.5 * k as f32 + e * after / (1.29 - 0.032 * fast);
        // Slow, the push is short.
        let wide = 0.60 + 0.40 * smooth(fast / 6.5);
        let plain = track(p, TRACK.len(), |i| TRACK[i].0, |i| TRACK[i].1);
        let c = smooth(self.cross.abs());
        let over = track(p, CROSS.len(), |i| CROSS[i], |i| if (self.cross > 0.0) == (k == 0) { UNDER[i] } else { OVER[i] });
        let mut stride = plain.lerp(over, c);
        // But as wide as ever: 1.2 m from foot to foot at 4.4 m/s on trails.
        stride.x *= 0.70 + 0.34 * smooth(fast / 3.6);
        stride.z *= wide;
        // At ease: one foot a little ahead.
        let rest = Vec3::new(0.115, 0.0, 0.055 * s);
        let ahead = if k == self.brace.1 { 0.27 } else { -0.24 };
        let rest = rest.lerp(Vec3::new(0.20, 0.0, ahead), smooth(self.braced));
        let stops = if self.runners().wheels() {
            // The foot that drags is behind the heel of the one that rolls.
            if self.drags(k) { Vec3::new(0.02, 0.0, -0.30) } else { Vec3::new(0.05, 0.0, 0.13) }
        } else {
            Vec3::new(0.19, 0.0, 0.07 * s * self.side)
        };
        let rest = rest.lerp(stops, smooth(self.stop));
        let mut at = rest.lerp(stride, e);
        at.x *= s;
        // Feet lag behind who speeds up, and are thrown ahead in a stop.
        self.at + self.velocity * after + Quat::from_rotation_y(self.yaw) * at * self.size - self.lean * (0.55 * self.size)
    }

    /// This foot is the one that drags in a stop on wheels.
    fn drags(&self, k: usize) -> bool {
        self.runners().wheels() && (self.side > 0.0) == (k == 0)
    }

    fn glide(&mut self, k: usize, dt: f32, still: f32) {
        let s = if k == 0 { 1.0 } else { -1.0 };
        let share = (self.phase + 0.5 * k as f32).rem_euclid(1.0);
        let (now, then) = (self.place(k, 0.0), self.place(k, AHEAD));
        let past = self.place(k, -dt);
        let up = now.y - self.at.y;
        let (yaw, stop, size, floor, fast) = (self.yaw, smooth(self.stop), self.size, self.at.y, self.velocity.length());
        let (wheels, drags, stand) = (self.runners().wheels(), self.drags(k), self.runners().stand());
        let other = self.step[1 - k] > 0.0 || !self.edges[1 - k].on;
        let step = &mut self.step[k];
        let e = &mut self.edges[k];
        let to = (then - e.at).with_y(0.0);
        // The blade points where the foot is to go, as far as a hip turns.
        let along = if to.length() > 0.05 { to.x.atan2(to.z) } else { yaw + 0.12 * s };
        // Backwards the blade is the same. It keeps to the end it has ahead, or it would flutter.
        let off = |a: f32| wrap_pi(a - yaw).abs() + if e.on { 0.6 * wrap_pi(a - e.yaw).abs() } else { 0.0 };
        let back = along + std::f32::consts::PI;
        let along = if off(along) > off(back) + 0.66 * if e.on { 0.4 } else { 1.0 } { back } else { along };
        let turn = (wrap_pi(along - yaw) * s).clamp(-0.45, 0.95) * s;
        // Wheels that drag stand across the way.
        let turn = turn * (1.0 - stop) + if drags { 1.35 * s * stop } else { 0.0 };
        // A blade can't go sideways: who turns away over it picks it up.
        let gone = (now - e.at).with_y(0.0);
        let gone = gone - gone.project_onto_normalized(Quat::from_rotation_y(e.yaw) * Vec3::Z);
        if *step > 0.0 || (up < 0.004 && e.on && !other && stop < 0.1 && gone.length() > 0.15 * size) {
            *step += dt / 0.24;
        }
        if up >= 0.004 || *step >= 1.0 {
            *step = 0.0;
        }
        e.on = up < 0.004 && *step == 0.0;
        if *step > 0.0 {
            // There with it when it is set down.
            let left = (1.0 - *step) * 0.24;
            let goal = (now + (then - now) * (left / AHEAD)).with_y(floor);
            let go = (goal - e.at).with_y(0.0) * (dt / (left + dt)).min(1.0);
            e.at = (e.at + go).with_y(floor + 0.05 * size * (std::f32::consts::PI * *step).sin());
            e.yaw = wrap_pi(e.yaw + wrap_pi(yaw + turn - e.yaw) * (1.0 - (-14.0 * dt).exp()));
            e.scrape = 0.0;
        } else if e.on {
            e.yaw = wrap_pi(e.yaw + wrap_pi(yaw + turn - e.yaw).clamp(-9.0 * dt, 9.0 * dt));
            let way = Quat::from_rotation_y(e.yaw) * Vec3::Z;
            let go = (now - e.at).with_y(0.0);
            // Along itself; sideways only when it scrapes, or when somebody
            // who stands sets a foot right.
            let across = go - way * go.dot(way);
            let give = if wheels && !drags { 0.0 } else { stop }.max(0.6 * still * dt);
            e.at += way * go.dot(way) + across * give;
            e.at.y = floor;
            e.scrape = across.length() * stop / dt.max(1e-4);
        } else {
            // Through the air it catches up with where it belongs.
            let left = ((1.0 - share) / (1.0 - OFF)).clamp(0.0, 1.0);
            // The heel comes up over the toes, and takes the ankle along: it is
            // the ankle that belongs there.
            let heel = Vec3::new(0.0, ANKLE + stand / size, -0.145) * size;
            let gone = Quat::from_rotation_x(e.pitch) * heel - heel;
            let gone = Quat::from_rotation_y(e.yaw) * gone;
            let (now, past) = ((now - gone).with_y((now.y - gone.y).max(floor)), past - gone);
            let err = (e.at - past).with_y(0.0);
            let keep = (-dt * (3.0 + 30.0 * (1.0 - left))).exp();
            e.at = now + err * keep;
            e.yaw = wrap_pi(e.yaw + wrap_pi(yaw + turn.clamp(-0.25, 0.25) - e.yaw) * (1.0 - (-10.0 * dt).exp()));
            e.scrape = 0.0;
        }
        let toe = smooth((share - 0.54) / 0.20) * (1.0 - smooth((share - 0.80) / 0.17)) * smooth(self.effort);
        // The shin lies level behind, and the boot goes with it.
        e.pitch += ((0.45 + 0.65 * smooth(fast / 7.0)) * toe - e.pitch) * (1.0 - (-20.0 * dt).exp());
        // A stiff boot leans with the shin.
        let hip = self.at + self.lean * (0.30 * size);
        let shin = (hip - e.at).with_y(0.0) / (0.92 * size);
        let left = Quat::from_rotation_y(e.yaw) * Vec3::X;
        let roll = (-shin.dot(left)).atan() * 0.85;
        e.roll += (roll.clamp(-0.75, 0.75) - e.roll) * (1.0 - (-18.0 * dt).exp());
    }

    /// The foot in the boot of a skate.
    pub(crate) fn sole(&self, k: usize) -> Sole {
        let (at, turn) = self.edges[k].frame(self.size);
        let ankle = at + turn * Vec3::new(0.0, ANKLE * self.size + self.runners().stand(), -0.035 * self.size);
        Sole { ankle, turn, toe: 0.0 }
    }

    /// The body as it is now, but for the arms.
    pub(crate) fn pose(&mut self, dt: f32, one: &One, g: &mut Globals) {
        let size = self.size;
        let fast = self.velocity.length();
        let (e, stop, brace) = (smooth(self.effort), smooth(self.stop), smooth(self.braced));
        let yaw = Quat::from_rotation_y(self.yaw);
        let w = TAU * self.phase;
        // Over the foot that glides, away from the one that pushes.
        let cross = smooth(self.cross.abs());
        let sway = 0.075 * e * (1.0 - 0.6 * cross) * (w - 0.35).cos();
        // The faster, the lower: at 7 to 8 m/s the hips are only 0.6 leg lengths
        // over the ankles that glide.
        // On wheels the knees bend 7.5 % less (de Boer 1987).
        let wheels = self.runners().wheels();
        let race = smooth(fast / 7.5) * if wheels { 0.78 } else { 1.0 };
        let ahead = 0.10 * self.shift * brace;
        let bow = 0.36 + (0.16 + 0.24 * race) * e + 0.10 * brace - 0.10 * stop;
        let low = 0.075 + (0.055 + 0.15 * race) * e + 0.05 * brace + 0.09 * stop * if wheels { 0.6 } else { 1.0 } + 0.05 * cross + self.low + 0.012 * e * (2.0 * w).cos();
        let mut hips = self.at + self.lean * (0.30 * size) + yaw * Vec3::new(sway, 0.0, ahead - 0.10 - 0.05 * e) * size;
        let tilt = yaw.inverse() * self.lean;
        let turn = yaw
            * Quat::from_rotation_z(-(tilt.x * 0.80).clamp(-0.55, 0.55) - 0.5 * sway)
            * Quat::from_rotation_x((tilt.z * 0.45).clamp(-0.40, 0.25))
            * Quat::from_rotation_y(-0.10 * e * w.cos() - if wheels { 0.0 } else { 0.35 } * stop * self.side);
        let want = self.at.y + (0.955 - low) * size + self.runners().stand();
        hips.y = want;
        let soles = [self.sole(0), self.sole(1)];
        let mut top = want;
        for (k, s) in soles.iter().enumerate() {
            let share = (self.phase + 0.5 * k as f32).rem_euclid(1.0);
            // A foot counts more and more before it comes down; never relax while its blade is still on the ice.
            let gone = if self.edges[k].on {
                0.0
            } else {
                e * smooth((share - OFF + 0.05) / 0.10) * (1.0 - smooth((share - 0.82) / 0.16))
            };
            top = top.min(one.hips_over(k, hips, turn, s.ankle) + 0.5 * gone * size);
        }
        let goal = (top - self.at.y).max(0.55 * size);
        let quick = if goal < self.height { 12.0 } else { 7.0 };
        let sink = (goal - self.height) * (1.0 - (-quick * dt).exp()) / dt.max(1e-4);
        self.sink += (sink - self.sink).clamp(-70.0 * dt, 40.0 * dt);
        self.sink = self.sink.clamp(-2.2, 1.8);
        self.height += self.sink * dt;
        hips.y = self.at.y + self.height;
        let breath = (self.clock * TAU / 3.4).sin();
        // Players in hard turns (motion capture, seen from behind): towards the
        // stick the trunk goes along, 38 degrees; away from it only the legs
        // and hips lean, and it stays within 12 of upright.
        let along = (tilt.x * self.stick / 0.30).clamp(-1.0, 1.0);
        let along = 0.25 + if along > 0.0 { 0.10 } else { 0.65 } * along;
        let bend = self.bend + Vec3::new(bow, 0.35 * sway + tilt.x * along, 0.12 * e * w.cos() + if wheels { 0.10 } else { 0.45 } * stop * self.side);
        // A free arm swings with the other leg: up behind, nearly straight, as
        // the foot on its own side lands, and folded before the chest as that
        // foot leaves the ice (the film of [`TRACK`]).
        let arms = [0, 1].map(|k| {
            let ahead = self.pumped(k);
            let swung = Vec3::new(0.34 - 0.12 * ahead, -0.55 + 1.50 * ahead, 0.35 + 1.25 * ahead);
            Vec3::new(0.15, 0.5 + 0.2 * fast.min(1.0), 0.5).lerp(swung, self.pump[k] * e * smooth(fast / 5.0)).to_array()
        });
        let c = Carriage { hips, turn, upper: Upper::standing(&self.style, breath), w, bend, soles, knees: [0.12; 2], arms };
        one.carry(&c, g);
        one.look(yaw, &Trunk { look: Vec3::ONE, ..Trunk::default() }, self.at + self.eyes, g);
        if self.give.is_none() {
            self.give = Give::new(&one.build.sk);
        }
        if let Some(give) = &mut self.give {
            give.rides(dt, one, g);
        }
    }
}

/// Somebody who skates, at this moment.
#[derive(Clone, Debug, Default)]
pub struct Gliding {
    pub body: Globals,
    pub fingers: [Fingers; 2],
    pub edges: Option<[Edge; 2]>,
}

/// Somebody who skates for its own sake: on ice, or on wheels along a road.
///
/// ```
/// use foreplay_motion::ice::{Glider, Gliding, Runners};
/// # use foreplay_motion::duo::Build;
/// # use bevy_math::Vec3;
/// # fn skates(build: Build) {
/// let mut me = Glider::new(build, Vec3::ZERO, 0.0).on(Runners::Quads);
/// let mut now = Gliding::default();
/// me.step(1.0 / 60.0, Vec3::Z * 4.0, &mut now);
/// # }
/// ```
#[derive(Clone)]
pub struct Glider {
    one: One,
    legs: Skates,
    /// Where they look, if not where they go.
    pub gaze: Option<Vec3>,
}

impl Glider {
    #[must_use]
    pub fn new(build: Build, at: Vec3, yaw: f32) -> Self {
        let mut one = One::new(build);
        one.calm = true;
        let legs = Skates::new(at, yaw, one.build.size);
        Self { one, legs, gaze: None }
    }

    /// Changes what is under the boots.
    #[must_use]
    pub fn on(mut self, runners: Runners) -> Self {
        self.legs.put_on(runners);
        self
    }

    /// Where they are on the ground, the way they face, and their velocity.
    #[must_use]
    pub fn place(&self) -> (Vec3, f32, Vec3) {
        (self.legs.at, self.legs.yaw, self.legs.velocity)
    }

    /// `dt` seconds later, towards the velocity `wish`.
    pub fn step(&mut self, dt: f32, wish: Vec3, out: &mut Gliding) {
        let l = &mut self.legs;
        l.gaze = self.gaze.unwrap_or(l.at + Quat::from_rotation_y(l.yaw) * Vec3::new(0.0, 1.45, 6.0) * l.size);
        l.step(dt, wish, None);
        l.pump = [1.0; 2];
        l.pose(dt, &self.one, &mut out.body);
        out.fingers = [Fingers { curl: 0.62, ..Fingers::default() }; 2];
        out.edges = Some(l.edges());
    }
}

/// How far an angle is turned from another, at most a quarter turn: a blade
/// has no front.
#[cfg(test)]
fn aside(a: f32, b: f32) -> f32 {
    let d = wrap_pi(a - b).abs();
    if d > std::f32::consts::FRAC_PI_2 { std::f32::consts::PI - d } else { d }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    /// Hard turns next to a captured player's, seen from behind: how far the
    /// trunk and the whole body lean, in degrees.
    #[test]
    fn a_hard_turn_leans_like_a_real_one() {
        let mut one = One::new(Build::plain(1.8));
        one.calm = true;
        for (to, trunk, name) in [(1.0f32, 38.0f32, "to the stick"), (-1.0, 12.0, "away from it")] {
            let mut s = Skates::new(Vec3::ZERO, 0.0, one.build.size);
            s.stick = 1.0;
            let mut g = Globals::default();
            let (mut leans, mut n) = ([0.0f32; 2], 0.0);
            for i in 0..60 * 8 {
                let turned = (i as f32 * DT - 4.0).max(0.0) * 1.4 * to;
                s.step(DT, Quat::from_rotation_y(turned) * Vec3::Z * 6.0, None);
                s.pose(DT, &one, &mut g);
                if i > 60 * 5 {
                    let left = Quat::from_rotation_y(s.heading) * Vec3::X * to;
                    let lean = |d: Vec3| d.dot(left).atan2(d.y).to_degrees();
                    let feet = (s.sole(0).ankle + s.sole(1).ankle) * 0.5;
                    let neck = g.pos[one.joints.neck[0]];
                    leans = [leans[0] + lean(neck - g.pos[0]), leans[1] + lean(neck - feet)];
                    n += 1.0;
                }
            }
            let [trunk_is, all] = leans.map(|l| l / n);
            assert!((trunk_is - trunk).abs() < 8.0 && (24.0..38.0).contains(&all), "{name}: {trunk_is}, {all}");
            println!("{name}: trunk {:.0}, the film {trunk}; all of it {:.0}, the film 28 to 35", trunk_is, all);
        }
    }

    /// A lap with starts, curves and stops: blades never go sideways but in a
    /// stop, and the body is smooth.
    #[test]
    fn blades_glide_along_themselves() {
        let mut one = One::new(Build::plain(1.8));
        one.calm = true;
        let mut s = Skates::new(Vec3::ZERO, 0.0, one.build.size);
        let mut g = Globals::default();
        let mut was: Option<(Globals, [Edge; 2])> = None;
        let (mut worst, mut hips, mut off, mut top, mut stopped, mut jerk) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, false, 0.0f32);
        let (mut pain, mut feet) = (0.0f32, 0.0f32);
        let mut before = Vec3::ZERO;
        for i in 0..60 * 24 {
            let t = i as f32 * DT;
            let wish = match t {
                t if t < 1.0 => Vec3::ZERO,
                t if t < 5.0 => Vec3::Z * 7.0,
                t if t < 11.0 => Quat::from_rotation_y((t - 5.0) * 0.9) * Vec3::Z * 6.0,
                t if t < 13.0 => Vec3::ZERO,
                t if t < 17.0 => Vec3::X * 4.0,
                t if t < 21.0 => Vec3::NEG_X * 5.0,
                _ => Vec3::ZERO,
            };
            s.step(DT, wish, None);
            s.pose(DT, &one, &mut g);
            top = top.max(s.velocity.length());
            stopped |= s.stop > 0.9;
            for k in 0..2 {
                off = off.max(g.pos[one.joints.legs[k][2]].distance(s.sole(k).ankle));
                pain = pain.max(one.rules.pain(&g, one.joints.legs[k][0])).max(one.rules.pain(&g, one.joints.legs[k][1]));
            }
            let at = g.pos[0];
            if let Some((old, edges)) = &was {
                let v = (at - old.pos[0]) / DT - s.velocity;
                hips = hips.max(v.length());
                if i > 2 {
                    jerk = jerk.max((v - before).length() / DT);
                }
                before = v;
                for (k, (a, b)) in edges.iter().zip(&s.edges()).enumerate() {
                    feet = feet.max((g.pos[one.joints.legs[k][2]] - old.pos[one.joints.legs[k][2]]).length() / DT);
                    if a.on && b.on && s.stop == 0.0 && s.velocity.length() > 0.9 {
                        let go = (b.at - a.at).with_y(0.0) / DT;
                        worst = worst.max(go.length() * aside(go.x.atan2(go.z), b.yaw).sin());
                    }
                }
            }
            was = Some((g.clone(), s.edges()));
        }
        println!("top {top:.1} m/s, sideways {worst:.3}, foot off {off:.3}, hips {hips:.2} m/s about, jerk {jerk:.0}, feet {feet:.1}, pain {pain:.2}");
        assert!(top > 6.0 && worst < 0.05 && off < 0.07 && feet < 14.0 && jerk < 80.0 && stopped);
    }

    /// Somebody who races, next to a real player filmed from the side at 7 to 8
    /// m/s: see [`TRACK`]. Lengths are in legs, from hip to ankle.
    #[test]
    fn a_race_goes_like_a_real_one() {
        let mut one = One::new(Build::plain(1.8));
        one.calm = true;
        let mut s = Skates::new(Vec3::ZERO, 0.0, one.build.size);
        let mut g = Globals::default();
        let mut rows = Vec::new();
        for i in 0..60 * 9 {
            s.step(DT, Vec3::Z * 8.6, None);
            s.pose(DT, &one, &mut g);
            if i < 60 * 7 {
                continue;
            }
            let [hip, knee, ankle] = one.joints.legs[0].map(|j| g.pos[j]);
            let long = hip.distance(knee) + knee.distance(ankle);
            let d = (ankle - (g.pos[one.joints.legs[1][0]] + hip) * 0.5) / long;
            let (up, down) = ((hip - knee).with_x(0.0), (ankle - knee).with_x(0.0));
            let neck = g.pos[one.joints.arms[0][0]] - hip;
            rows.push((s.phase, d, up.angle_between(down).to_degrees(), neck.z.atan2(neck.y).to_degrees(), s.edges[0].on));
        }
        let at = |p: f32| rows.iter().min_by(|a, b| aside_of(a.0, p).total_cmp(&aside_of(b.0, p))).unwrap();
        for p in 0..20 {
            let (_, d, knee, trunk, on) = at(p as f32 / 20.0);
            println!("{:.2}: out {:.2} up {:.2} ahead {:.2} knee {knee:.0} trunk {trunk:.0} {}", p as f32 / 20.0, d.x, d.y, d.z, if *on { "ice" } else { "" });
        }
        println!("{:.1} m/s", s.velocity.length());
        // When, and how far ahead of the hips the ankle is in the film.
        for (p, ahead) in [(0.0, 0.23), (0.10, 0.27), (0.26, 0.17), (0.44, 0.13), (0.56, 0.03), (0.69, -0.52), (0.76, -0.50), (0.84, -0.30), (0.905, -0.02)] {
            let d = at(p).1;
            assert!((d.z - ahead).abs() < 0.13, "at {p}: {:.2}, the film {ahead}", d.z);
        }
        let glide: Vec<_> = rows.iter().filter(|r| r.4 && r.0 < 0.4).collect();
        let mean = |f: &dyn Fn(&(f32, Vec3, f32, f32, bool)) -> f32| glide.iter().map(|r| f(r)).sum::<f32>() / glide.len() as f32;
        let (high, knee, trunk) = (-mean(&|r| r.1.y), mean(&|r| r.2), mean(&|r| r.3));
        println!("hips {high:.2}, knee {knee:.0}, trunk {trunk:.0}");
        assert!((0.55..0.72).contains(&high) && (85.0..112.0).contains(&knee) && (28.0..46.0).contains(&trunk));
    }

    /// On wheels: the way of the feet is as wide as that of 698 skaters filmed
    /// on trails (15 to 85 of 100 take 0.91 to 1.54 m), a stop as long as
    /// theirs, and only the foot that drags in a stop goes sideways.
    #[test]
    fn wheels_roll_like_real_ones() {
        for on in [Runners::Inline, Runners::Quads] {
            let mut me = Glider::new(Build::plain(1.75), Vec3::ZERO, 0.0).on(on);
            let mut now = Gliding::default();
            let (mut wide, mut worst, mut off) = ([9.0f32, -9.0f32], 0.0f32, 0.0f32);
            let (mut from, mut fast) = (0.0, 0.0);
            let mut was: Option<[Edge; 2]> = None;
            for i in 0..60 * 22 {
                let t = i as f32 * DT;
                me.step(DT, if t < 10.0 { Vec3::Z * 4.4 } else { Vec3::ZERO }, &mut now);
                let (at, _, v) = me.place();
                let edges = now.edges.unwrap();
                if (7.0..10.0).contains(&t) {
                    for e in &edges {
                        wide = [wide[0].min(e.at.x), wide[1].max(e.at.x)];
                    }
                    (from, fast) = (at.z, v.length());
                }
                for k in 0..2 {
                    off = off.max(now.body.pos[me.one.joints.legs[k][2]].distance(me.legs.sole(k).ankle));
                    if let Some(old) = &was
                        && old[k].on
                        && edges[k].on
                        && v.length() > 0.9
                        && !(me.legs.stop > 0.0 && me.legs.drags(k))
                    {
                        let go = (edges[k].at - old[k].at).with_y(0.0) / DT;
                        worst = worst.max(go.length() * aside(go.x.atan2(go.z), edges[k].yaw).sin());
                    }
                }
                was = Some(edges);
            }
            let (at, _, v) = me.place();
            // From the outside of one boot to that of the other.
            let (wide, stop) = (wide[1] - wide[0] + 0.10, at.z - from);
            println!("{on:?}: {fast:.1} m/s, {wide:.2} m wide, stops in {stop:.1} m, sideways {worst:.3}, foot off {off:.3}");
            assert!(v.length() < 0.05 && (0.91..1.54).contains(&wide) && (4.6..9.6).contains(&stop) && worst < 0.05 && off < 0.05);
        }
    }

    /// Between two places in a stride.
    fn aside_of(a: f32, b: f32) -> f32 {
        let d = (a - b).rem_euclid(1.0);
        d.min(1.0 - d)
    }
}
