// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Somebody on their own two feet, one planned step at a time.
//!
//! A foot that stands stays where it is until it lifts, and before it lifts it
//! is known where it will land. That is what games with the feet need: a step
//! can be told to go through a ball on its way ([`Legs::touch`]), and a whole
//! kick ([`Act`]) takes over between two steps and gives back to the next.
//! [`crate::soccer`] and [`crate::footbag`] play with it.

use crate::give::Give;
use crate::body::{heel_turn, heel_up};
use crate::limbs::{One, Trunk};
use crate::own::{Steps, Style, Upper, smooth, upper};
use crate::skeleton::{Globals, wrap_pi};
use bevy_math::{Quat, Vec3};
use std::f32::consts::{PI, TAU};

/// Ankle over a flat sole, and from it ahead to the ball of the foot.
pub(crate) const ANKLE: f32 = 0.08;
pub(crate) const FORE: f32 = 0.13;
const GRAVITY: f32 = 9.81;
/// From the hips' joint to that of a leg, down.
const SOCKET: Vec3 = Vec3::new(0.085, -0.05, 0.0);
const LEG: f32 = 0.84;

/// A foot in the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Sole {
    pub(crate) ankle: Vec3,
    pub(crate) turn: Quat,
    /// How far the toes are bent up against it.
    pub(crate) toe: f32,
}

impl Sole {
    fn toward(self, to: Self, share: f32) -> Self {
        Self { ankle: self.ankle.lerp(to.ankle, share), turn: self.turn.slerp(to.turn, share), toe: self.toe + (to.toe - self.toe) * share }
    }
}

/// A place to stand: the floor below the ankle, and the way the toes point.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Print {
    pub(crate) at: Vec3,
    pub(crate) yaw: f32,
}

impl Print {
    pub(crate) fn sole(self, size: f32) -> Sole {
        Sole { ankle: self.at + Vec3::Y * (ANKLE * size), turn: Quat::from_rotation_y(self.yaw), toe: 0.0 }
    }
}

/// Somewhere a foot goes through, and how fast.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Knot {
    pub(crate) t: f32,
    pub(crate) sole: Sole,
    pub(crate) velocity: Vec3,
}

/// How the body is held at some moment of an [`Act`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Hold {
    pub(crate) t: f32,
    /// Bow, lean to the left, turn to the left.
    pub(crate) bend: Vec3,
    pub(crate) low: f32,
    /// Each arm out to its side and forward, radians, and its elbow's bend.
    pub(crate) arms: [[f32; 3]; 2],
    /// How far the knee of the acting leg points out, radians.
    pub(crate) knee: f32,
}

impl Hold {
    fn toward(&self, to: &Self, x: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * x;
        Self {
            t: mix(self.t, to.t),
            bend: self.bend.lerp(to.bend, x),
            low: mix(self.low, to.low),
            arms: std::array::from_fn(|k| std::array::from_fn(|n| mix(self.arms[k][n], to.arms[k][n]))),
            knee: mix(self.knee, to.knee),
        }
    }
}

/// Something one leg does while the other stands: times count from the
/// moment it is all about, so it begins before 0.
#[derive(Clone, Debug)]
pub(crate) struct Act {
    /// The leg that does it.
    pub(crate) foot: usize,
    pub(crate) t: f32,
    /// Where the other one comes down first, and when.
    pub(crate) plant: Option<(f32, Print)>,
    /// The way of the foot from when it lifts to where it lands.
    pub(crate) path: Vec<Knot>,
    /// The way of the hips over the ground: when, where and how fast.
    pub(crate) hips: Vec<(f32, Vec3, Vec3)>,
    pub(crate) yaw: Vec<(f32, f32)>,
    pub(crate) holds: Vec<Hold>,
}

impl Act {
    pub(crate) fn end(&self) -> f32 {
        self.path.last().map_or(0.0, |k| k.t)
    }
}

/// A way through the air that starts as it was and ends as it should.
#[derive(Clone, Copy, Debug)]
struct Air {
    from: Sole,
    velocity: Vec3,
    /// The share of the swing it began at.
    since: f32,
    hit: Option<Knot>,
}

#[derive(Clone, Copy, Debug)]
struct Foot {
    print: Print,
    air: Option<Air>,
    sole: Sole,
    speed: Vec3,
    /// How much of its way through the air is done.
    gone: f32,
    /// How far the heel comes up because the leg is too short.
    heel: f32,
}

/// The whole body, but for what the hands and the eyes do.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Carriage {
    pub(crate) hips: Vec3,
    pub(crate) turn: Quat,
    pub(crate) upper: Upper,
    /// Where in the stride, for the swing of arms and hips.
    pub(crate) w: f32,
    pub(crate) bend: Vec3,
    pub(crate) soles: [Sole; 2],
    /// How far each knee points out.
    pub(crate) knees: [f32; 2],
    pub(crate) arms: [[f32; 3]; 2],
}

impl One {
    /// How high the hips' joint may be for a leg to reach an ankle.
    pub(crate) fn hips_over(&self, leg: usize, hips: Vec3, turn: Quat, ankle: Vec3) -> f32 {
        let size = self.build.size;
        let s = if leg == 0 { 1.0 } else { -1.0 };
        let socket = turn * (SOCKET * Vec3::new(s, 1.0, 1.0) * size);
        let flat = (hips + socket - ankle).with_y(0.0).length();
        let long = LEG * 0.985 * size;
        ankle.y - socket.y + (long * long - flat * flat).max(0.04 * size * size).sqrt()
    }

    /// By how much the hips have to come along a leg so that it reaches the ankle, softly over the last `soft` metres.
    pub(crate) fn stretch(&self, leg: usize, hips: Vec3, turn: Quat, ankle: Vec3, soft: f32) -> Vec3 {
        let size = self.build.size;
        let s = if leg == 0 { 1.0 } else { -1.0 };
        let line = hips + turn * (SOCKET * Vec3::new(s, 1.0, 1.0) * size) - ankle;
        let over = line.length() - LEG * 0.985 * size;
        line.normalize_or(Vec3::Y) * (over.max(0.0) + soft * (-over.abs() / soft).exp().ln_1p())
    }

    pub(crate) fn carry(&self, c: &Carriage, g: &mut Globals) {
        let (sk, j) = (&self.build.sk, &self.joints);
        let mut rot = vec![Quat::IDENTITY; sk.names.len()];
        upper(sk, &mut rot, c.w, &c.upper);
        for (i, share) in j.trunk.into_iter().zip([0.40, 0.20, 0.20, 0.20]) {
            let v = c.bend * share;
            rot[i] = Quat::from_rotation_y(v.z) * Quat::from_rotation_z(-v.y) * Quat::from_rotation_x(v.x) * rot[i];
        }
        rot[j.trunk[0]] = c.turn * rot[j.trunk[0]];
        sk.fk(c.hips, &rot, g);
        for k in 0..2 {
            let s = if k == 0 { 1.0 } else { -1.0 };
            let leg = j.legs[k];
            let sole = c.soles[k];
            let foot = sole.turn * Vec3::Z;
            // The knee goes over the toes, or where it is told.
            let ahead = (c.turn * Quat::from_rotation_y(c.knees[k] * s) * Vec3::Z * 1.2 + foot.with_y(0.0)).normalize_or(foot);
            self.limb(leg, sole.ankle, ahead, Vec3::NEG_Y, Vec3::Z, g);
            self.set(leg[2], sole.turn, g);
            if let Some(toe) = sk.parents.iter().position(|p| *p == Some(leg[2])) {
                self.set(toe, sole.turn * Quat::from_rotation_x(-sole.toe), g);
            }
            let chest = g.rot[j.trunk[3]];
            let [out, fore, bend] = c.arms[k];
            let q = chest * Quat::from_rotation_z(out * s) * Quat::from_rotation_x(-fore) * chest.inverse();
            self.rules.spin(g, j.arms[k][1], q);
            if bend != 0.0 {
                let elbow = j.arms[k][2];
                let q = g.rot[elbow] * Quat::from_rotation_y(-bend * s) * g.rot[elbow].inverse();
                self.rules.spin(g, elbow, q);
            }
        }
    }
}

pub(crate) fn hermite(a: Vec3, va: Vec3, b: Vec3, vb: Vec3, x: f32, takes: f32) -> Vec3 {
    let (x2, x3) = (x * x, x * x * x);
    a * (2.0 * x3 - 3.0 * x2 + 1.0) + va * (takes * (x3 - 2.0 * x2 + x)) + b * (3.0 * x2 - 2.0 * x3) + vb * (takes * (x3 - x2))
}

/// Where a foot is on its way at `t`.
pub(crate) fn along(path: &[Knot], t: f32) -> Sole {
    let i = path.partition_point(|k| k.t <= t).clamp(1, path.len() - 1);
    let (a, b) = (&path[i - 1], &path[i]);
    let takes = (b.t - a.t).max(1e-4);
    let x = ((t - a.t) / takes).clamp(0.0, 1.0);
    let s = a.sole.toward(b.sole, smooth(x));
    Sole { ankle: hermite(a.sole.ankle, a.velocity, b.sole.ankle, b.velocity, x, takes), ..s }
}

/// Mixes over time: `f` of the two moments around `t` and how far between.
fn keyed<T, R>(keys: &[T], at: impl Fn(&T) -> f32, t: f32, f: impl Fn(&T, &T, f32) -> R) -> Option<R> {
    if keys.is_empty() {
        return None;
    }
    let i = keys.partition_point(|k| at(k) <= t).clamp(1, keys.len().max(2) - 1);
    let (a, b) = (&keys[i - 1], keys.get(i).unwrap_or(&keys[i - 1]));
    let x = (t - at(a)) / (at(b) - at(a)).max(1e-4);
    Some(f(a, b, x.clamp(0.0, 1.0)))
}

fn mix(a: f32, b: f32, x: f32) -> f32 {
    a + (b - a) * x
}

/// How somebody of 1.75 m gets along at a speed.
struct Pace {
    steps: Steps,
    /// How much under way, and how much of that is a run.
    going: f32,
    run: f32,
    out: f32,
}

impl Pace {
    fn at(speed: f32) -> Self {
        let run = smooth((speed - 1.75) / 0.9);
        let going = smooth(speed / 1.1);
        let f = ((speed - 3.7) / 3.7).clamp(-0.3, 1.1);
        let walk_s = mix(0.80, 1.06, smooth(speed / 1.2)) - 0.10 * (speed - 1.35).clamp(0.0, 1.5);
        let steps = Steps {
            speed,
            stride_s: mix(walk_s, mix(0.70, 0.588, f), run),
            duty: mix(0.62, mix(0.29, 0.21, f), run),
            strike: mix(18.0, 3.0, run) * going,
            push: mix(44.0, 50.0, run) * going,
            lift: mix(mix(0.05, 0.035, going), mix(0.17, 0.33, f), run),
            lift_early: 0.77,
            trail: mix(0.07, 0.05, run) * going,
            spin: 0.0,
            off: crate::own::Off::PLAIN,
        };
        Self { steps, going, run, out: mix(0.105, mix(0.07, 0.04, run), going) }
    }

    /// Height of the hips in the stride, and their sway.
    fn hips(&self, w: f32) -> (f32, f32) {
        let walk = 0.915 + 0.020 * (1.0 - (2.0 * w - 0.5).cos());
        let run = 0.90 - 0.030 * (2.0 * w - TAU * self.steps.duty).cos();
        let y = mix(0.952, mix(walk, run, self.run), self.going);
        let sway = mix(0.024, 0.010, self.run) * self.going * (w - 0.5).sin();
        (y, sway)
    }

    fn upper(&self, style: &Style, speed: f32, breath: f32) -> Upper {
        let f = ((speed - 3.7) / 3.7).clamp(-0.3, 1.1);
        let k = (speed / 1.3).min(1.4);
        let walk = Upper {
            lean: style.lean + 1.0,
            head_down: style.head_down,
            arm_swing: style.arm_swing * k,
            arm_back: 1.0,
            elbow: style.elbow,
            elbow_swing: style.arm_swing * 0.45,
            hip_turn: style.hip_turn,
            hip_drop: style.hip_drop,
            arm_down: 79.0,
            twist: 0.0,
        };
        let run = Upper {
            lean: mix(9.0, 14.0, f),
            head_down: style.head_down,
            arm_swing: mix(26.0, 42.0, f) + style.arm_swing * 0.4,
            arm_back: mix(14.0, 8.0, f),
            elbow: 86.0,
            elbow_swing: mix(12.0, 18.0, f),
            hip_turn: style.hip_turn + mix(3.0, 6.0, f),
            hip_drop: style.hip_drop * 0.8,
            arm_down: 71.0,
            twist: 0.0,
        };
        Upper::standing(style, breath).lerp(&walk.lerp(&run, self.run), self.going)
    }
}

/// Somebody who stands, walks and runs, and does things with the feet.
#[derive(Clone)]
pub(crate) struct Legs {
    /// Below the hips on the floor. Whoever has the legs sets the velocity
    /// and the heading; everything else comes of it.
    pub(crate) at: Vec3,
    pub(crate) velocity: Vec3,
    pub(crate) yaw: f32,
    pub(crate) style: Style,
    /// Ready for something: how low they stand.
    pub(crate) low: f32,
    /// What they look at.
    pub(crate) gaze: Vec3,
    size: f32,
    phase: f32,
    feet: [Foot; 2],
    rests: bool,
    was: (Vec3, f32),
    /// How the velocity changes, and how fast they turn.
    gain: Vec3,
    turning: f32,
    act: Option<Act>,
    hold: Hold,
    /// How they hold themselves while no leg is up.
    pub(crate) rest: Hold,
    /// The speed that the body above the legs moves for.
    pace_of: f32,
    eyes: Vec3,
    height: f32,
    clock: f32,
    /// Waist, back and neck of whoever stands on them; `None` until they are first shown.
    give: Option<Give>,
    give_root: Option<Vec3>,
}

impl Legs {
    pub(crate) fn new(at: Vec3, yaw: f32, size: f32) -> Self {
        let turn = Quat::from_rotation_y(yaw);
        let feet = [1.0, -1.0].map(|s| {
            let print = Print { at: at + turn * Vec3::new(0.105 * s, 0.0, 0.0) * size, yaw: yaw + 0.14 * s };
            Foot { print, air: None, sole: print.sole(size), speed: Vec3::ZERO, gone: 0.0, heel: 0.0 }
        });
        Self {
            at,
            velocity: Vec3::ZERO,
            yaw,
            style: Style::default(),
            low: 0.0,
            gaze: at + turn * Vec3::new(0.0, 1.5, 6.0),
            size,
            phase: 0.0,
            feet,
            rests: true,
            was: (Vec3::ZERO, yaw),
            gain: Vec3::ZERO,
            turning: 0.0,
            act: None,
            hold: Hold::default(),
            rest: Hold::default(),
            pace_of: 0.0,
            eyes: turn * Vec3::new(0.0, 1.5, 6.0),
            height: 0.95 * size,
            clock: 0.0,
            give: None,
            give_root: None,
        }
    }

    /// Clears spine/neck spring state after a teleport.
    pub(crate) fn reset_give(&mut self) {
        if let Some(give) = &mut self.give {
            give.reset();
        }
        self.give_root = None;
    }

    /// Whether a foot is on the ground.
    pub(crate) fn stands(&self, foot: usize) -> bool {
        self.feet[foot].air.is_none()
    }

    pub(crate) fn sole(&self, foot: usize) -> Sole {
        self.feet[foot].sole
    }

    pub(crate) fn foot_speed(&self, foot: usize) -> Vec3 {
        self.feet[foot].speed
    }

    pub(crate) fn print(&self, foot: usize) -> Print {
        self.feet[foot].print
    }

    pub(crate) fn acts(&self) -> Option<&Act> {
        self.act.as_ref()
    }

    fn pace(&self) -> Pace {
        let v = self.velocity.with_y(0.0);
        let mut p = Pace::at(v.length() / self.size);
        // Feet roll from heel to toes only on the way ahead.
        let ahead = (Quat::from_rotation_y(-self.yaw) * v).z / v.length().max(0.05);
        p.steps = p.steps.eased(smooth(ahead * 1.3));
        p
    }

    /// Share of the stride of a foot; it stands up to the duty.
    fn share(&self, foot: usize) -> f32 {
        (self.phase + 0.5 * foot as f32).rem_euclid(1.0)
    }

    #[cfg(test)]
    pub(crate) fn stance_share(&self, foot: usize) -> f32 {
        self.share(foot) / self.pace().steps.duty
    }

    /// Where a foot would come down next.
    fn next(&self, foot: usize, p: &Pace) -> Print {
        let s = if foot == 0 { 1.0 } else { -1.0 };
        let left = (1.0 - self.share(foot)) * p.steps.stride_s;
        let ahead = left + 0.5 * p.steps.duty * p.steps.stride_s;
        let yaw = self.yaw + (self.turning * ahead).clamp(-0.9, 0.9);
        let side = Vec3::new(p.out * s, 0.0, -p.steps.trail) * self.size;
        // Against what pushes them: ahead to brake, outside in a curve.
        let brace = (-self.gain * (0.75 * 0.9 * self.size / GRAVITY)).clamp_length_max(0.24 * self.size);
        let v = self.velocity + self.gain * (0.3 * ahead);
        // Feet turn half way along when they go sideways.
        let way = Quat::from_rotation_y(-yaw) * self.velocity;
        let aside = if way.z < -0.2 * way.length() { 0.0 } else { 0.45 * way.x.atan2(way.z.max(0.0) + 0.3) * p.going };
        Print {
            at: (self.at + v * ahead + Quat::from_rotation_y(yaw) * side + brace).with_y(self.at.y),
            yaw: yaw + aside + mix(0.14, 0.09, p.going) * s,
        }
    }

    /// The foot goes on its way through `sole` with `velocity`, `after`
    /// seconds from now, if it is in the air for so long. `false` when not.
    pub(crate) fn touch(&mut self, foot: usize, after: f32, sole: Sole, velocity: Vec3) -> bool {
        let p = self.pace();
        let swing = (1.0 - p.steps.duty) * p.steps.stride_s;
        let u = (self.share(foot) - p.steps.duty) / (1.0 - p.steps.duty);
        let at = u + after / swing;
        let f = &mut self.feet[foot];
        if self.act.is_some() || !(0.0..0.93).contains(&at) || u < 0.0 {
            return false;
        }
        let Some(air) = &mut f.air else { return false };
        *air = Air { from: f.sole, velocity: f.speed, since: u, hit: Some(Knot { t: at, sole, velocity }) };
        true
    }

    /// The ball moved on a little otherwise: the foot goes for where it will
    /// be. How long until it gets there, by the steps as they are now.
    pub(crate) fn follow(&mut self, foot: usize, sole: impl Fn(f32) -> Sole) -> Option<f32> {
        let p = self.pace();
        let u = (self.share(foot) - p.steps.duty) / (1.0 - p.steps.duty);
        let hit = self.feet[foot].air.as_mut()?.hit.as_mut()?;
        let left = (hit.t - u) * (1.0 - p.steps.duty) * p.steps.stride_s;
        if left > 0.0 {
            hit.sole = sole(left);
        }
        Some(left)
    }

    /// How long until this foot is `u` (0 to 1) through its swing.
    pub(crate) fn swings_in(&self, foot: usize, u: f32) -> f32 {
        let p = self.pace();
        let x = p.steps.duty + u * (1.0 - p.steps.duty);
        (x - self.share(foot)) * p.steps.stride_s
    }

    /// Takes over from the steps. The path is completed at its front with how
    /// the foot is now.
    pub(crate) fn begin(&mut self, mut act: Act) {
        let f = self.feet[act.foot];
        if act.path.first().is_none_or(|k| k.t > act.t) {
            act.path.insert(0, Knot { t: act.t, sole: f.sole, velocity: f.speed });
        }
        act.hips.insert(0, (act.t, self.at, self.velocity));
        // A foot goes no further from the hip than its leg is long.
        let n = act.path.len();
        for (i, k) in act.path.iter_mut().enumerate().skip(1) {
            if i + 1 < n && k.t != 0.0 {
                let hips = keyed(&act.hips, |h| h.0, k.t, |a, b, x| hermite(a.1, a.2, b.1, b.2, x, b.0 - a.0)).unwrap_or(self.at);
                let hip = hips.with_y(self.at.y + 0.87 * self.size);
                k.sole.ankle = hip + (k.sole.ankle - hip).clamp_length_max(0.80 * self.size);
            }
        }
        act.yaw.insert(0, (act.t, self.yaw));
        act.holds.insert(0, Hold { t: act.t, ..self.hold });
        if let Some((t, print)) = &mut act.plant {
            let other = &mut self.feet[1 - act.foot];
            other.air = Some(Air { from: other.sole, velocity: other.speed, since: act.t, hit: None });
            *t = t.max(act.t + 0.05);
            other.print = *print;
        }
        self.rests = false;
        self.act = Some(act);
    }

    pub(crate) fn step(&mut self, dt: f32) {
        self.clock += dt;
        if self.act.is_some() {
            self.go_on(dt);
        } else {
            self.stride(dt);
        }
        let turned = wrap_pi(self.yaw - self.was.1) / dt.max(1e-4);
        let gain = ((self.velocity - self.was.0) / dt.max(1e-4)).with_y(0.0).clamp_length_max(8.0);
        self.was = (self.velocity, self.yaw);
        self.turning += (turned.clamp(-9.0, 9.0) - self.turning) * (1.0 - (-14.0 * dt).exp());
        self.gain += (gain - self.gain) * (1.0 - (-11.0 * dt).exp());
        let eyes = self.gaze - self.at;
        self.eyes += (eyes - self.eyes) * (1.0 - (-9.0 * dt).exp());
    }

    /// The next moment of an act.
    fn go_on(&mut self, dt: f32) {
        let Some(mut act) = self.act.take() else { return };
        act.t += dt;
        let t = act.t;
        if let Some((at, v)) = keyed(&act.hips, |h| h.0, t, |a, b, x| {
            let takes = (b.0 - a.0).max(1e-4);
            let p = |x: f32| hermite(a.1, a.2, b.1, b.2, x, takes);
            (p(x), (p(x + 1e-2) - p(x - 1e-2)) / (2e-2 * takes))
        }) {
            self.velocity = if t >= act.hips.last().map_or(0.0, |h| h.0) { act.hips.last().map_or(v, |h| h.2) } else { v }.with_y(0.0);
            self.at = at.with_y(self.at.y);
        }
        if let Some(yaw) = keyed(&act.yaw, |y| y.0, t, |a, b, x| a.1 + wrap_pi(b.1 - a.1) * smooth(x)) {
            self.yaw = wrap_pi(yaw);
        }
        if let Some(h) = keyed(&act.holds, |h| h.t, t, |a, b, x| a.toward(b, smooth(x))) {
            self.hold = h;
        }
        let size = self.size;
        if let Some((lands, print)) = act.plant {
            let f = &mut self.feet[1 - act.foot];
            if let Some(air) = f.air {
                let was = f.sole.ankle;
                let x = ((t - air.since) / (lands - air.since)).clamp(0.0, 1.0);
                let to = print.sole(size);
                let far = air.from.ankle.distance(to.ankle);
                f.sole = air.from.toward(to, smooth(x));
                f.sole.ankle = hermite(air.from.ankle, air.velocity, to.ankle, Vec3::ZERO, x, lands - air.since);
                f.sole.ankle.y = f.sole.ankle.y.max(print.at.y + ANKLE * size) + 0.10 * far.min(1.0) * size * (PI * x).sin().powi(2);
                f.speed = (f.sole.ankle - was) / dt.max(1e-4);
                if x >= 1.0 {
                    f.air = None;
                }
            } else {
                (f.sole, f.speed) = (print.sole(size), Vec3::ZERO);
            }
        } else {
            let f = &mut self.feet[1 - act.foot];
            (f.air, f.speed) = (None, Vec3::ZERO);
            let flat = f.print.sole(size);
            f.sole = f.sole.toward(flat, 1.0 - (-20.0 * dt).exp());
        }
        let end = act.end();
        let f = &mut self.feet[act.foot];
        let was = f.sole.ankle;
        f.sole = along(&act.path, t);
        f.speed = (f.sole.ankle - was) / dt.max(1e-4);
        f.air = Some(Air { from: f.sole, velocity: f.speed, since: 0.0, hit: None });
        if t < end {
            self.act = Some(act);
            return;
        }
        // Down again: the steps go on from this foot.
        let turn = f.sole.turn * Vec3::Z;
        let yaw = turn.x.atan2(turn.z);
        let (z, ..) = Pace::at(self.velocity.with_y(0.0).length() / size).steps.stance(0.0);
        let at = f.sole.ankle.with_y(self.at.y) - Quat::from_rotation_y(yaw) * Vec3::Z * (z * size);
        f.print = Print { at, yaw };
        f.gone = 0.0;
        (f.air, f.speed) = (None, Vec3::ZERO);
        self.phase = if act.foot == 0 { 0.0 } else { 0.5 };
        self.rests = false;
    }

    fn stride(&mut self, dt: f32) {
        self.at += self.velocity * dt;
        self.hold = self.hold.toward(&self.rest, 1.0 - (-7.0 * dt).exp());
        let p = self.pace();
        let speed = self.velocity.with_y(0.0).length() / self.size;
        let homes = [0, 1].map(|k| {
            let s = if k == 0 { 1.0 } else { -1.0 };
            Print { at: self.at + Quat::from_rotation_y(self.yaw) * Vec3::new(0.105 * s * self.size, 0.0, 0.0), yaw: self.yaw + 0.14 * s }
        });
        let off = [0, 1].map(|k| self.feet[k].print.at.distance(homes[k].at) / self.size + 0.25 * wrap_pi(self.feet[k].print.yaw - homes[k].yaw).abs());
        if self.rests {
            if speed < 0.15 && off[0].max(off[1]) < 0.15 {
                for f in &mut self.feet {
                    (f.sole, f.speed) = (f.sole.toward(f.print.sole(self.size), 1.0 - (-14.0 * dt).exp()), Vec3::ZERO);
                }
                return;
            }
            // The foot goes first that is further from where it should be, or
            // on the side they go to.
            let left = (Quat::from_rotation_y(-self.yaw) * self.velocity).x * 0.3 + off[0] - off[1] > 0.0;
            self.phase = p.steps.duty + if left { 0.0 } else { 0.5 };
            self.rests = false;
        } else {
            // A foot that is left far behind is picked up sooner.
            let far = (0..2).filter(|k| self.stands(*k)).map(|k| self.feet[k].print.at.distance(self.at) / self.size).fold(0.0, f32::max);
            let hurry = 1.0 + (4.0 * (far - 0.50 - 0.05 * speed)).clamp(0.0, 0.9);
            self.phase = (self.phase + hurry * dt / p.steps.stride_s).rem_euclid(1.0);
        }
        for k in 0..2 {
            let x = self.share(k);
            let to = self.next(k, &p);
            let size = self.size;
            let duty = p.steps.duty;
            let f = &mut self.feet[k];
            let was = f.sole.ankle;
            let turn = Quat::from_rotation_y;
            // How a foot stands at this share of its time on the ground.
            let standing = |print: Print, s: f32| {
                let (z, y, pitch) = p.steps.stance(s);
                let q = turn(print.yaw);
                Sole { ankle: print.at + (q * Vec3::Z * z + Vec3::Y * y) * size, turn: q * Quat::from_rotation_x(pitch.to_radians()), toe: pitch.max(0.0).to_radians() }
            };
            // Who slows down or speeds up spends another share of the stride
            // on the ground: a foot that just left does not stand again.
            let away = f.air.is_some() && x > 0.5 * duty;
            if x < duty && !away {
                f.gone = 0.0;
                if f.air.take().is_some() {
                    // Where it came down is where it stays.
                    let down = f.sole.ankle - f.sole.turn * Vec3::new(0.0, ANKLE, 0.0) * size;
                    let toes = f.sole.turn * Vec3::Z;
                    f.print = Print { at: down.with_y(self.at.y), yaw: toes.x.atan2(toes.z) };
                    let (z, ..) = p.steps.stance(x / duty);
                    f.print.at -= turn(f.print.yaw) * Vec3::Z * (z * size) + (f.sole.turn * Vec3::NEG_Y * ANKLE * size).with_y(0.0);
                }
                let want = standing(f.print, x / duty);
                f.sole = f.sole.toward(want, 1.0 - (-45.0 * dt).exp());
            } else {
                let air = *f.air.get_or_insert(Air { from: f.sole, velocity: Vec3::ZERO, since: 0.0, hit: None });
                let u = ((x - duty) / (1.0 - duty)).clamp(f.gone, 1.0);
                f.gone = u;
                let swing = (1.0 - duty) * p.steps.stride_s;
                let end = standing(to, 0.0);
                if let Some(hit) = air.hit {
                    let path = [
                        Knot { t: air.since * swing, sole: air.from, velocity: air.velocity },
                        Knot { t: hit.t * swing, ..hit },
                        Knot { t: swing, sole: end, velocity: Vec3::NEG_Y * 0.3 },
                    ];
                    f.sole = along(&path, u * swing);
                    let low = self.at.y + 0.07 * size;
                    f.sole.ankle.y = f.sole.ankle.y.max(low);
                } else {
                    let far = f.print.at.distance(to.at) / size;
                    let e = smooth(u);
                    let was_down = air.from;
                    f.sole = was_down.toward(end, e);
                    f.sole.ankle.y += p.steps.lift * size * (0.35 + far / 0.4).min(1.0) * (PI * u.powf(p.steps.lift_early)).sin();
                    f.sole.turn = was_down.turn.slerp(end.turn, smooth(u * 1.15));
                    f.sole.toe = was_down.toe * (1.0 - smooth(u * 3.0));
                }
            }
            f.speed = (f.sole.ankle - was) / dt.max(1e-4);
        }
        let near = off[0].max(off[1]) < 0.10;
        if speed < 0.12 && self.feet.iter().all(|f| f.air.is_none()) && near {
            self.rests = true;
        }
    }

    /// The body as it is now.
    pub(crate) fn pose(&mut self, dt: f32, one: &One, g: &mut Globals) {
        let sim_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        let size = self.size;
        let speed = self.velocity.with_y(0.0).length() / size;
        let to = if self.act.is_some() { 0.0 } else { speed };
        self.pace_of += (to - self.pace_of) * (1.0 - (-13.0 * sim_dt).exp());
        let p = Pace::at(self.pace_of);
        let speed = self.pace_of;
        let w = TAU * self.phase;
        let yaw = Quat::from_rotation_y(self.yaw);
        // Into what pushes them.
        let push = yaw.inverse() * self.gain / GRAVITY;
        let tilt = Quat::from_rotation_z(-(push.x * 0.55).clamp(-0.35, 0.35)) * Quat::from_rotation_x((push.z * 0.45).clamp(-0.30, 0.30));
        let turn = yaw * tilt;
        let (y, sway) = p.hips(w);
        let low = self.low.max(self.hold.low);
        let mut hips = self.at + yaw * Vec3::new(sway, 0.0, -0.10 * self.hold.bend.x - 0.45 * low.min(0.25)) * size;
        hips.y = self.at.y + (y - low) * size;
        let mut top = hips.y;
        for k in 0..2 {
            let f = &self.feet[k];
            let most = one.hips_over(k, hips, turn, f.sole.ankle);
            // A foot that is about to land counts more and more.
            let gone = match (&self.act, f.air) {
                (_, None) => 0.0,
                (None, Some(_)) => 1.0 - smooth((self.share(k) - 0.80) / 0.2),
                (Some(a), Some(_)) if k == a.foot => 1.0 - smooth(1.0 + (a.t - a.end()) / 0.12),
                (Some(a), Some(_)) => 1.0 - smooth(1.0 + (a.t - a.plant.map_or(0.0, |p| p.0)) / 0.12),
            };
            let give = if f.air.is_none() { 0.05 } else { 0.0 };
            top = top.min(most + (0.6 * gone + give) * size);
        }
        // The hips do not jump, and may only sink as fast as legs give.
        let want = (top - self.at.y).max((0.74 - low) * size);
        let quick = if want < self.height { 34.0 } else { 16.0 };
        self.height += (want - self.height) * (1.0 - (-quick * sim_dt).exp());
        hips.y = self.at.y + self.height;
        let mut soles = self.feet.map(|f| f.sole);
        for (k, s) in soles.iter_mut().enumerate() {
            if self.feet[k].air.is_none() {
                // What stands too far away comes up on its ball.
                let side = if k == 0 { 1.0 } else { -1.0 };
                let socket = hips + turn * (SOCKET * Vec3::new(side, 1.0, 1.0) * size);
                let ball = s.turn * Vec3::new(0.0, -ANKLE + 0.02, FORE) * size;
                let up = heel_up(socket, s.ankle, ball, LEG * 0.99 * size);
                let heel = &mut self.feet[k].heel;
                *heel += (up - *heel).clamp(-5.0 * sim_dt, 7.0 * sim_dt);
                let up = *heel;
                let q = heel_turn(ball, up);
                s.ankle += ball - q * ball;
                s.turn = q * s.turn;
                s.toe += up;
            } else {
                self.feet[k].heel = 0.0;
            }
        }
        let breath = (self.clock * TAU / 4.2).sin();
        let mut knees = [0.05; 2];
        if let Some(a) = &self.act {
            knees[a.foot] = self.hold.knee;
        }
        // Who gets down bows, and the arms still hang.
        let bow = 4.5 * low.min(0.08) + 1.9 * (low - 0.08).max(0.0);
        let arms = self.hold.arms.map(|[out, fore, elbow]| [out, fore + 0.8 * bow, elbow]);
        let c = Carriage { hips, turn, upper: p.upper(&self.style, speed, breath), w, bend: self.hold.bend + Vec3::X * bow, soles, knees, arms };
        one.carry(&c, g);
        one.look(yaw, &Trunk { look: Vec3::ONE, ..Trunk::default() }, self.at + self.eyes, g);
        for k in 0..2 {
            let arm = one.joints.arms[k];
            // Arms are told roughly; the shoulders make it easy.
            for j in [arm[1], arm[2]] {
                if let (Some(rule), Some(up)) = (one.rules.rules[j], one.build.sk.parents[j]) {
                    let q = g.rot[up] * rule.ease(g.rot[up].inverse() * g.rot[j]);
                    one.set(j, q, g);
                }
            }
        }
        if self.give.is_none() {
            self.give = Give::new(&one.build.sk);
        }
        if let Some(give) = &mut self.give {
            let root = g.pos[one.joints.trunk[0]];
            if !root.is_finite() || !dt.is_finite() {
                give.reset();
                self.give_root = None;
            } else if dt > 0.0 {
                let max_step = (12.0 * dt).max(1.0);
                let jumped = self
                    .give_root
                    .is_some_and(|was| was.distance_squared(root) > max_step * max_step);
                if dt > 0.25 || jumped {
                    give.reset();
                    self.give_root = Some(root);
                } else {
                    self.give_root = Some(root);
                    give.rides(dt, one, g);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::duo::Build;

    const DT: f32 = 1.0 / 60.0;

    #[test]
    fn give_teleport_and_dt_guards() {
        let one = One::new(Build::plain(1.75));
        let mut live = Legs::new(Vec3::ZERO, 0.0, one.build.size);
        let mut stiff = live.clone();
        let mut gl = Globals::default();
        let mut gs = Globals::default();
        let chest = one.joints.trunk[3];
        let head = one.joints.neck[2];

        // Prime Give with a brisk acceleration.
        for _ in 0..20 {
            live.velocity += Vec3::Z * (5.0 * DT);
            stiff.velocity += Vec3::Z * (5.0 * DT);
            live.step(DT);
            stiff.step(DT);
            live.pose(DT, &one, &mut gl);
            stiff.give.get_or_insert_with(|| Give::new(&one.build.sk).unwrap()).much = 0.0;
            stiff.pose(DT, &one, &mut gs);
        }
        assert!(live.give_root.is_some());

        // Teleport > (12*dt).max(1.0) without calling reset_give() resets cleanly.
        let jump = Vec3::new(10.0, 0.0, 0.0);
        live.at += jump;
        stiff.at += jump;
        live.pose(DT, &one, &mut gl);
        stiff.pose(DT, &one, &mut gs);
        let angle_deg = |a: Quat, b: Quat| {
            let q = (a.conjugate() * b).normalize();
            (2.0 * Vec3::new(q.x, q.y, q.z).length().atan2(q.w.abs())).to_degrees()
        };
        let d_chest = angle_deg(gl.rot[chest], gs.rot[chest]);
        let d_head = angle_deg(gl.rot[head], gs.rot[head]);
        assert!(d_chest < 1e-3 && d_head < 1e-3, "teleport spike {d_chest} {d_head}");

        // dt > 0.25 resets cleanly without NaN or hang.
        live.pose(0.5, &one, &mut gl);
        assert!(gl.pos.iter().all(|v| v.is_finite()));
        assert!(gl.rot.iter().all(|q| q.is_finite()));

        // NaN dt resets Give and clears give_root safely.
        live.pose(f32::NAN, &one, &mut gl);
        assert!(live.give_root.is_none());

        // reset_give clears give_root explicitly.
        let mut reset_case = Legs::new(Vec3::ZERO, 0.0, one.build.size);
        let mut gr = Globals::default();
        reset_case.pose(DT, &one, &mut gr);
        assert!(reset_case.give_root.is_some());
        reset_case.reset_give();
        assert!(reset_case.give_root.is_none());
    }
}

#[cfg(test)]
pub(crate) mod check {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    /// What must hold whatever they do: how fast a standing foot slides, how
    /// fast hands and hips go, how far a foot is from where it should be,
    /// what hurts, and how far a foot is under the floor.
    #[derive(Default)]
    pub(crate) struct Watch {
        was: Option<(Globals, [bool; 2])>,
        pub(crate) slide: f32,
        pub(crate) fast: f32,
        pub(crate) jerk: f32,
        pub(crate) off: f32,
        pub(crate) pain: f32,
        pub(crate) under: f32,
    }

    impl Watch {
        pub(crate) fn see(&mut self, one: &One, legs: &Legs, now: &Globals) {
            let j = &one.joints;
            let stands = [0, 1].map(|k| legs.stands(k));
            if let Some((was, stood)) = &self.was {
                for k in 0..2 {
                    let [_, _, foot] = j.legs[k];
                    let toe = foot + 1;
                    if stands[k] && stood[k] {
                        // Heel or ball: whichever carries it stays put.
                        let size = one.build.size;
                        let v = [Vec3::new(0.0, -ANKLE, -0.055), Vec3::new(0.0, -ANKLE, 0.13)]
                            .map(|p| {
                                let at = |g: &Globals| (g.pos[foot] + g.rot[foot] * p * size).with_y(0.0);
                                at(now).distance(at(was)) / DT
                            })
                            .into_iter()
                            .fold(f32::MAX, f32::min);
                        self.slide = self.slide.max(v);
                    }
                    self.under = self.under.min(now.pos[toe].y.min(now.pos[foot].y));
                    let want = legs.sole(k).ankle;
                    if legs.acts().is_some() {
                        self.off = self.off.max(now.pos[foot].distance(want));
                    }
                    let hand = j.arms[k][3];
                    self.fast = self.fast.max(now.pos[hand].distance(was.pos[hand]) / DT);
                }
                self.jerk = self.jerk.max(now.pos[0].distance(was.pos[0]) / DT);
            }
            for l in j.legs {
                self.pain = self.pain.max(one.rules.pain(now, l[0])).max(one.rules.pain(now, l[1]));
            }
            self.was = Some((now.clone(), stands));
        }
    }
}
