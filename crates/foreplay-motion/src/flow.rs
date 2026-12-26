// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! One movement grows into the next, and the body keeps its balance all the time.
//!
//! Whatever moves somebody (a measured throw, a walk, hands on a ball) says each moment how the
//! body should be. [`Flow`] stands between that and the body that is shown, for every activity
//! the same:
//!
//! * No joint changes its speed faster than a muscle could make it. Where one movement stops
//!   and another begins, the body goes on with the speed it has and swings over into the new
//!   one: hips first, then the back, then the arms. Nobody has to say that there is a join. In
//!   the middle of a movement nothing is changed.
//! * Its weight is a weight: it is moved only by the ground pushing at some place under the
//!   feet ([`Hof and others 2005`](https://doi.org/10.1016/j.jbiomech.2004.03.025)). Who bends
//!   over puts the hips back, who holds something heavy leans away from it, who stops sways.
//!
//! Hands and feet that have hold of something stay exactly there.
//!
//! How heavy each part is and where its middle lies: de Leva 1996, mean of women and men
//! ([10.1016/0021-9290(95)00178-6](https://doi.org/10.1016/0021-9290(95)00178-6)). How fast a
//! joint may change its speed is read off our measured throws, ducks and lifts. How long a join
//! takes to fade is set by eye.
//!
//! For whoever decides what comes next: the eyes of people making tea were on the next thing
//! [`EYES_LEAVE`] before they were done with the last, and on it [`EYES_LEAD`] before the hand
//! ([Land and others 1999](https://doi.org/10.1068/p2935)).

use crate::skeleton::{Globals, Skeleton, yaw_of};
use bevy_math::{Quat, Vec2, Vec3};

/// The eyes are on a thing this long before the hands do something with it (s).
pub const EYES_LEAD: f32 = 0.56;
/// And go on to the next one this long before the hands are done with the last (s).
pub const EYES_LEAVE: f32 = 0.61;

const GRAVITY: f32 = 9.81;

/// The parts of a body: from which joint to which, share of the weight, and how far along its
/// middle is.
const PARTS: [(&str, &str, f32, f32); 12] = [
    ("Neck2", "HeadEnd", 0.0681, 0.51),
    ("Hips", "Neck1", 0.4302, 0.495),
    ("LeftArm", "LeftForeArm", 0.0263, 0.576),
    ("RightArm", "RightForeArm", 0.0263, 0.576),
    ("LeftForeArm", "LeftHand", 0.0150, 0.457),
    ("RightForeArm", "RightHand", 0.0150, 0.457),
    ("LeftHand", "LeftHandEnd", 0.0059, 0.355),
    ("RightHand", "RightHandEnd", 0.0059, 0.355),
    ("LeftLeg", "LeftShin", 0.1447, 0.385),
    ("RightLeg", "RightShin", 0.1447, 0.385),
    // Shank and foot in one: the foot has its middle just ahead of the ankle.
    ("LeftShin", "LeftFoot", 0.0590, 0.565),
    ("RightShin", "RightFoot", 0.0590, 0.565),
];

/// Where the weight of a body is.
#[derive(Clone, Debug)]
pub struct Weight {
    parts: Vec<(usize, usize, f32, f32)>,
}

impl Weight {
    /// `None` for a skeleton with other names than [`crate::own::skeleton`].
    #[must_use]
    pub fn of(sk: &Skeleton) -> Option<Self> {
        let parts = PARTS.iter().map(|&(a, b, share, along)| Some((sk.find(&[a])?, sk.find(&[b])?, share, along)));
        Some(Self { parts: parts.collect::<Option<_>>()? })
    }

    /// The middle of all of it.
    #[must_use]
    pub fn middle(&self, g: &Globals) -> Vec3 {
        let mut sum = (Vec3::ZERO, 0.0);
        for &(a, b, share, along) in &self.parts {
            sum = (sum.0 + g.pos[a].lerp(g.pos[b], along) * share, sum.1 + share);
        }
        sum.0 / sum.1
    }
}

/// What holds the body and what it holds.
#[derive(Clone, Copy, Debug)]
pub struct Holds {
    /// The share of the weight on each foot, left and right: 0 for one in the air.
    pub feet: [f32; 2],
    /// How firmly each hand has to be where it is asked to be, 0 to 1: 1 on a thing that it
    /// pushes or lifts.
    pub hands: [f32; 2],
    /// Something it carries: where, and how heavy beside the body.
    pub load: Option<(Vec3, f32)>,
    /// How much it stands rather than walks, 0 to 1. Who walks is always falling a little, and
    /// catches that with the next step.
    pub stands: f32,
}

impl Default for Holds {
    fn default() -> Self {
        Self { feet: [0.5; 2], hands: [0.0; 2], load: None, stands: 1.0 }
    }
}

/// How one joint takes a change.
#[derive(Clone, Copy, Debug)]
struct Takes {
    joint: usize,
    /// Its speed changes by so much at most (rad/s²).
    most: f32,
    /// Seconds in which half of a join has faded.
    half: f32,
}

/// Something turned that follows what is asked, but never jerks.
#[derive(Clone, Copy, Debug, Default)]
struct Eased {
    /// How fast what is asked goes, as far as it is believed.
    rate: Vec3,
    /// How far what is shown is from what is asked, and how that changes.
    off: Vec3,
    off_rate: Vec3,
}

impl Eased {
    /// What is asked went on by `moved`: how far off it to show now.
    fn step(&mut self, moved: Vec3, most: f32, half: f32, dt: f32) -> Vec3 {
        let change = (moved / dt - self.rate).clamp_length_max(most * dt);
        self.rate += change;
        // What it cannot have done is not shown at once.
        self.off -= moved - self.rate * dt;
        let y = 2.0 * std::f32::consts::LN_2 / half;
        let j = self.off_rate + self.off * y;
        let e = (-y * dt).exp();
        (self.off, self.off_rate) = (e * (self.off + j * dt), e * (self.off_rate - j * (y * dt)));
        self.off
    }
}

/// The weight of a body over its feet, on the ground.
#[derive(Clone, Copy, Debug)]
struct Weighs {
    at: Vec2,
    rate: Vec2,
    /// Where it was asked to be.
    asked: Vec2,
}

/// One body that is asked for one movement after another. Give it every moment through
/// [`Flow::step`].
#[derive(Clone, Debug)]
pub struct Flow {
    weight: Option<Weight>,
    takes: Vec<Takes>,
    legs: [[usize; 3]; 2],
    arms: [[usize; 3]; 2],
    /// Joints of the legs, which follow hips and feet.
    below: Vec<usize>,
    /// Size of the body against our 1.75 m skeleton.
    size: f32,
    was: Option<(Vec<Quat>, Vec3)>,
    turns: Vec<Eased>,
    hips: Eased,
    weighs: Option<Weighs>,
    shift: Vec3,
    /// Where the weight of the shown body was.
    shown: Option<Vec2>,
    margin: f32,
    /// How firmly each hand holds and how much it stands by now: nothing lets go at once.
    firm: [f32; 2],
    stands: f32,
}

fn turn_vector(q: Quat) -> Vec3 {
    if q.w < 0.0 { -q } else { q }.to_scaled_axis()
}

impl Flow {
    /// `None` for a skeleton with other names than [`crate::own::skeleton`].
    #[must_use]
    pub fn new(sk: &Skeleton) -> Option<Self> {
        let f = |n: &str| sk.find(&[n]);
        let side = |s: &str, n: [&str; 3]| Some([f(&format!("{s}{}", n[0]))?, f(&format!("{s}{}", n[1]))?, f(&format!("{s}{}", n[2]))?]);
        let legs = [side("Left", ["Leg", "Shin", "Foot"])?, side("Right", ["Leg", "Shin", "Foot"])?];
        let arms = [side("Left", ["Arm", "ForeArm", "Hand"])?, side("Right", ["Arm", "ForeArm", "Hand"])?];
        let mut below = vec![];
        let mut takes = vec![];
        for j in 0..sk.len() {
            let mut up = Some(j);
            while let Some(k) = up {
                if legs.iter().any(|l| l[0] == k) {
                    below.push(j);
                    break;
                }
                up = sk.parents[k];
            }
            let name = sk.names[j].as_str();
            let (most, half) = match name.trim_start_matches("Left").trim_start_matches("Right") {
                "Hips" => (60.0, 0.085),
                "Spine1" | "Spine2" | "Chest" => (50.0, 0.105),
                "Neck1" | "Neck2" | "Head" => (70.0, 0.080),
                "Shoulder" => (90.0, 0.120),
                "Arm" => (240.0, 0.130),
                "ForeArm" => (320.0, 0.140),
                _ => (400.0, 0.150),
            };
            takes.push(Takes { joint: j, most, half });
        }
        let takes = takes.into_iter().filter(|t| !below.contains(&t.joint)).collect::<Vec<_>>();
        let size = sk.offsets[legs[0][1]].length() / 0.43;
        Some(Self {
            weight: Weight::of(sk),
            turns: vec![Eased::default(); takes.len()],
            takes,
            legs,
            arms,
            below,
            size,
            was: None,
            hips: Eased::default(),
            weighs: None,
            shift: Vec3::ZERO,
            shown: None,
            margin: 0.0,
            firm: [0.0; 2],
            stands: 1.0,
        })
    }

    /// Start anew, for a body that was put somewhere else.
    pub fn reset(&mut self) {
        self.was = None;
        self.weighs = None;
        self.shown = None;
        self.shift = Vec3::ZERO;
        self.hips = Eased::default();
        self.turns.fill(Eased::default());
    }

    /// How far, on the ground, the weight of the body as it is shown is inside its feet, with the
    /// speed it has (m). Below 0 it could not stay up without a step.
    #[must_use]
    pub fn margin(&self) -> f32 {
        self.margin
    }

    /// `dt` seconds later: `g` comes as asked for, and goes as the body does it.
    pub fn step(&mut self, sk: &Skeleton, dt: f32, holds: &Holds, g: &mut Globals) {
        if dt <= 0.0 {
            return;
        }
        let asked = g.clone();
        let begins = self.was.is_none();
        let near = |now: f32, to: f32, takes: f32| if begins { to } else { now + (to - now).clamp(-dt / takes, dt / takes) };
        self.firm = std::array::from_fn(|k| near(self.firm[k], holds.hands[k], if holds.hands[k] > self.firm[k] { 0.25 } else { 0.40 }));
        self.stands = near(self.stands, holds.stands, 0.45);
        let smooth = crate::own::smooth;
        let holds = &Holds { hands: self.firm.map(smooth), stands: smooth(self.stands), ..*holds };
        let mut local: Vec<Quat> = (0..sk.len()).map(|j| sk.parents[j].map_or(g.rot[j], |up| g.rot[up].inverse() * g.rot[j])).collect();
        let root = g.pos[0];
        if let Some((was, was_root)) = self.was.replace((local.clone(), root)) {
            for (e, t) in self.turns.iter_mut().zip(&self.takes) {
                let j = t.joint;
                let off = e.step(turn_vector(local[j] * was[j].inverse()), t.most, t.half, dt);
                local[j] = (Quat::from_scaled_axis(off) * local[j]).normalize();
            }
            let off = self.hips.step(root - was_root, 14.0 * self.size, 0.095, dt);
            sk.fk(root + off, &local, g);
        }
        self.reaches(sk, holds, &asked, g);
        self.balances(sk, dt, holds, &asked, g);
        self.measures(sk, dt, holds, g);
    }

    /// Feet, and hands that hold something, go back to where they were asked to be.
    fn reaches(&self, sk: &Skeleton, holds: &Holds, asked: &Globals, g: &mut Globals) {
        for leg in self.legs {
            for j in leg {
                g.rot[j] = asked.rot[j];
            }
            stretch(sk, g, leg, asked.pos[leg[2]]);
        }
        for (k, arm) in self.arms.into_iter().enumerate() {
            let firm = holds.hands[k];
            if firm > 0.0 {
                let hand = g.rot[arm[2]].slerp(asked.rot[arm[2]], firm);
                let to = g.pos[arm[2]].lerp(asked.pos[arm[2]], firm);
                stretch(sk, g, arm, to);
                g.rot[arm[2]] = hand;
            }
        }
        // What hangs on them comes along.
        for j in 0..sk.len() {
            if let Some(up) = sk.parents[j] {
                let limb = self.legs.iter().chain(&self.arms).any(|l| l.contains(&j));
                if !limb {
                    if self.below.contains(&j) {
                        g.rot[j] = asked.rot[j];
                    } else if self.arms.iter().any(|a| a[2] == up) {
                        g.rot[j] = g.rot[up] * (asked.rot[up].inverse() * asked.rot[j]);
                    }
                    g.pos[j] = g.pos[up] + g.rot[up] * sk.offsets[j];
                }
            }
        }
    }

    /// The corners of what the feet stand on, round the middle of all.
    fn soles(&self, sk: &Skeleton, holds: &Holds, g: &Globals) -> Vec<Vec2> {
        let mut all = vec![];
        for (leg, load) in self.legs.into_iter().zip(holds.feet) {
            if load < 0.03 {
                continue;
            }
            let turn = g.rot[leg[2]];
            let flat = |v: Vec3| (turn * v).with_y(0.0).normalize_or_zero();
            let (ahead, side) = (flat(Vec3::Z), flat(Vec3::X));
            // From the heel to the ball: nobody stands on the tips of the toes.
            let toe = sk.parents.iter().position(|p| *p == Some(leg[2])).map_or(0.13, |t| sk.offsets[t].z);
            for (z, x) in [(-0.04, -0.03), (-0.04, 0.03), (toe / self.size, 0.04), (toe / self.size, -0.04)] {
                let p = g.pos[leg[2]] + (ahead * z + side * x) * self.size;
                all.push(Vec2::new(p.x, p.z));
            }
        }
        hull(all)
    }

    fn balances(&mut self, sk: &Skeleton, dt: f32, holds: &Holds, asked: &Globals, g: &mut Globals) {
        let Some(weight) = &self.weight else { return };
        let c = Self::heavy(weight, holds, g);
        let ground = Vec2::new(c.x, c.z);
        let soles = self.soles(sk, holds, asked);
        let was = *self.weighs.get_or_insert(Weighs { at: ground, rate: Vec2::ZERO, asked: ground });
        let speed = ((ground - was.asked) / dt).clamp_length_max(3.0);
        if soles.len() < 3 || holds.stands <= 0.0 {
            // On its way it goes where it goes, and has that speed when it stops.
            self.weighs = Some(Weighs { at: ground, rate: speed, asked: ground });
            self.shift *= (-8.0 * dt).exp();
        } else {
            let low = self.legs.iter().map(|l| asked.pos[l[2]].y).fold(f32::MAX, f32::min);
            let quick = (GRAVITY / (c.y - low).max(0.3)).sqrt();
            // It wants to be where the movement has it, and well inside its feet.
            let inside = shrunk(&soles, 0.35);
            let want = nearest(&inside, ground);
            let steps = (dt * 240.0).ceil().max(1.0);
            let h = dt / steps;
            let (mut at, mut rate) = (was.at, was.rate);
            for _ in 0..steps as usize {
                let k = 5.5f32;
                let pull = (want - at) * (k * k) - rate * (2.0 * k);
                // The ground pushes from somewhere under the feet, and from nowhere else.
                let from = nearest(&soles, at - pull / (quick * quick));
                rate += (at - from) * (quick * quick * h);
                at += rate * h;
                // Before it falls over, it holds on to what its feet stand in.
                let ahead = at + rate / quick;
                let over = nearest(&soles, ahead) - ahead;
                rate += over * quick;
            }
            // Not to be saved by standing still.
            let far = (at - ground).clamp_length_max(0.16 * self.size);
            self.weighs = Some(Weighs { at: ground + far, rate, asked: ground });
            // Legs stay behind when the hips go: those go a little further.
            let to = Vec3::new(far.x, 0.0, far.y) * (1.18 * holds.stands);
            self.shift = to;
        }
        if self.shift.length_squared() < 1e-10 {
            return;
        }
        // The hips go, and the feet and the hands that hold something stay.
        let (shift, top) = (self.shift, g.pos[0].y);
        for (j, p) in g.pos.iter_mut().enumerate() {
            if !self.below.contains(&j) {
                *p += shift;
            }
        }
        // No further than the legs reach.
        for leg in self.legs {
            let long = 0.995 * (sk.offsets[leg[1]].length() + sk.offsets[leg[2]].length());
            let hip = g.pos[0] + g.rot[0] * sk.offsets[leg[0]];
            let foot = asked.pos[leg[2]];
            let was = (asked.pos[leg[0]] - foot).length().max(long);
            let flat = (hip - foot).with_y(0.0).length();
            let most = foot.y + (was * was - flat * flat).max(0.0).sqrt();
            let sinks = (hip.y - most).clamp(0.0, 0.12 * self.size);
            if sinks > 0.0 {
                for (j, p) in g.pos.iter_mut().enumerate() {
                    if !self.below.contains(&j) {
                        p.y -= sinks;
                    }
                }
            }
        }
        debug_assert!(g.pos[0].y <= top + 1e-4);
        for leg in self.legs {
            g.pos[leg[0]] = g.pos[0] + g.rot[0] * sk.offsets[leg[0]];
        }
        self.reaches(sk, holds, asked, g);
    }

    /// Where the weight with a load is.
    fn heavy(weight: &Weight, holds: &Holds, g: &Globals) -> Vec3 {
        let own = weight.middle(g);
        holds.load.map_or(own, |(at, much)| (own + at * much) / (1.0 + much))
    }

    fn measures(&mut self, sk: &Skeleton, dt: f32, holds: &Holds, g: &Globals) {
        let Some(weight) = &self.weight else { return };
        let c = Self::heavy(weight, holds, g);
        let at = Vec2::new(c.x, c.z);
        let was = self.shown.replace(at).unwrap_or(at);
        let soles = self.soles(sk, holds, g);
        if soles.len() < 3 {
            self.margin = 0.0;
            return;
        }
        let low = self.legs.iter().map(|l| g.pos[l[2]].y).fold(f32::MAX, f32::min);
        let ahead = at + (at - was) / dt * ((c.y - low).max(0.3) / GRAVITY).sqrt();
        let far = edge(&soles, ahead).distance(ahead);
        self.margin = if inside(&soles, ahead) { far } else { -far };
    }

    /// Which way it faces, by what was asked last.
    #[must_use]
    pub fn faces(&self) -> Option<f32> {
        self.was.as_ref().map(|w| yaw_of(w.0[0]))
    }
}

/// Two bones, turned as little as it takes to bring their end there: what they were rolled and
/// which way the middle joint points stays.
fn stretch(sk: &Skeleton, g: &mut Globals, [a, b, c]: [usize; 3], to: Vec3) {
    let (la, lb) = (sk.offsets[b].length(), sk.offsets[c].length());
    let from = g.pos[a];
    let (up, low) = (g.rot[a] * sk.offsets[b], g.rot[b] * sk.offsets[c]);
    let way = to - from;
    // The last bit of reach is eased into, so that nothing snaps straight.
    let (soft, rest) = ((la + lb) * 0.994, (la + lb) * 0.0055);
    let far = way.length().max((la - lb).abs() + 0.05);
    let long = if far > soft { soft + rest * (1.0 - (-(far - soft) / rest).exp()) } else { far };
    let bend = |d: f32| ((la * la + lb * lb - d * d) / (2.0 * la * lb)).clamp(-1.0, 1.0).acos();
    // Over which axis it is bent: a straight one bends as its middle joint does at rest.
    let own = if sk.offsets[b].x.abs() > sk.offsets[b].y.abs() { g.rot[b] * Vec3::Y * -sk.offsets[b].x.signum() } else { g.rot[b] * Vec3::X };
    let axis = (up.cross(low) + own * (0.02 * la * lb)).normalize_or(own);
    let more = bend((up + low).length()) - bend(long);
    let low_turn = Quat::from_axis_angle(axis, more);
    let end = up + low_turn * low;
    let aim = Quat::from_rotation_arc(end.normalize_or(Vec3::NEG_Y), way.normalize_or(Vec3::NEG_Y));
    g.rot[a] = (aim * g.rot[a]).normalize();
    g.rot[b] = (aim * low_turn * g.rot[b]).normalize();
    g.pos[b] = from + g.rot[a] * sk.offsets[b];
    g.pos[c] = g.pos[b] + g.rot[b] * sk.offsets[c];
}

/// The corners round a handful of places, in order.
fn hull(mut all: Vec<Vec2>) -> Vec<Vec2> {
    if all.len() < 3 {
        return all;
    }
    all.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    let mut out: Vec<Vec2> = Vec::with_capacity(all.len() + 1);
    for half in 0..2 {
        let first = out.len();
        let mut add = |p: Vec2| {
            while out.len() >= first + 2 && (out[out.len() - 1] - out[out.len() - 2]).perp_dot(p - out[out.len() - 1]) <= 0.0 {
                out.pop();
            }
            out.push(p);
        };
        if half == 0 {
            all.iter().for_each(|&p| add(p));
        } else {
            all.iter().rev().for_each(|&p| add(p));
        }
        out.pop();
    }
    out
}

/// The same, drawn in towards its middle.
fn shrunk(corners: &[Vec2], by: f32) -> Vec<Vec2> {
    let mid = corners.iter().sum::<Vec2>() / corners.len() as f32;
    corners.iter().map(|p| p.lerp(mid, by)).collect()
}

fn inside(corners: &[Vec2], p: Vec2) -> bool {
    (0..corners.len()).all(|k| {
        let (a, b) = (corners[k], corners[(k + 1) % corners.len()]);
        (b - a).perp_dot(p - a) >= 0.0
    })
}

/// The nearest place on the edge.
fn edge(corners: &[Vec2], p: Vec2) -> Vec2 {
    let on = (0..corners.len()).map(|k| {
        let (a, b) = (corners[k], corners[(k + 1) % corners.len()]);
        a + (b - a) * ((p - a).dot(b - a) / (b - a).length_squared().max(1e-9)).clamp(0.0, 1.0)
    });
    on.min_by(|a, b| a.distance_squared(p).total_cmp(&b.distance_squared(p))).unwrap_or(p)
}

/// Itself inside, else the nearest place on the edge.
fn nearest(corners: &[Vec2], p: Vec2) -> Vec2 {
    if inside(corners, p) { p } else { edge(corners, p) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::duo::Build;
    use crate::own;
    use crate::snowball::{Order, Playing, Thrower};
    use crate::wade::Wish;

    const DT: f32 = 1.0 / 60.0;

    /// Standing, bent forward so far, arms raised so far.
    fn stands(sk: &Skeleton, bow: f32, arms: f32) -> Globals {
        let mut local = vec![Quat::IDENTITY; sk.len()];
        for n in ["Spine1", "Spine2", "Chest"] {
            local[sk.find(&[n]).unwrap()] = Quat::from_rotation_x(bow / 3.0);
        }
        for (n, s) in [("LeftArm", 1.0), ("RightArm", -1.0)] {
            local[sk.find(&[n]).unwrap()] = Quat::from_rotation_z(s * (arms - 1.35));
        }
        for (n, a) in [("LeftLeg", -0.12), ("LeftShin", 0.24), ("RightLeg", -0.12), ("RightShin", 0.24)] {
            local[sk.find(&[n]).unwrap()] = Quat::from_rotation_x(a);
        }
        let mut g = Globals::default();
        sk.fk(Vec3::Y * 0.93, &local, &mut g);
        g
    }

    fn change(sk: &Skeleton, all: &[Globals], joint: &str) -> f32 {
        let j = sk.find(&[joint]).unwrap();
        let local = |g: &Globals| sk.parents[j].map_or(g.rot[j], |up| g.rot[up].inverse() * g.rot[j]);
        let rate = |a: &Globals, b: &Globals| turn_vector(local(b) * local(a).inverse()) / DT;
        all.windows(3).map(|w| (rate(&w[1], &w[2]) - rate(&w[0], &w[1])).length() / DT).fold(0.0, f32::max)
    }

    /// From one pose to another in no time: the body takes its time, one part after the other,
    /// and gets there.
    #[test]
    fn a_cut_becomes_a_movement() {
        let sk = own::skeleton();
        let mut flow = Flow::new(&sk).unwrap();
        let mut all = vec![];
        let ways = [stands(&sk, 0.0, 0.0), stands(&sk, 0.9, 1.2)];
        for f in 0..150 {
            let mut g = ways[usize::from(f >= 30)].clone();
            flow.step(&sk, DT, &Holds::default(), &mut g);
            all.push(g);
        }
        let (spine, arm) = (change(&sk, &all, "Spine1"), change(&sk, &all, "LeftArm"));
        println!("spine {spine:.0}, arm {arm:.0} rad/s2");
        assert!(spine < 90.0 && arm < 330.0, "{spine} {arm}");
        let (end, to) = (all.last().unwrap(), &ways[1]);
        for n in ["Chest", "LeftHand", "RightHand"] {
            let j = sk.find(&[n]).unwrap();
            assert!(end.rot[j].angle_between(to.rot[j]) < 0.02, "{n} does not get there");
        }
        // The feet never moved.
        let foot = sk.find(&["LeftFoot"]).unwrap();
        assert!(all.iter().all(|g| g.pos[foot].distance(ways[0].pos[foot]) < 2e-3));
    }

    /// A movement that a body can make is left alone.
    #[test]
    fn an_even_movement_stays_as_it_is() {
        let sk = own::skeleton();
        let mut flow = Flow::new(&sk).unwrap();
        let chest = sk.find(&["Chest"]).unwrap();
        for f in 0..300 {
            let bow = 0.12 - 0.12 * (f as f32 * DT * 2.0).cos();
            let to = stands(&sk, bow, 2.0 * bow);
            let mut g = to.clone();
            flow.step(&sk, DT, &Holds::default(), &mut g);
            assert!(g.rot[chest].angle_between(to.rot[chest]) < 0.01);
        }
    }

    /// Who bends over puts the hips back, more so with something heavy before them; and the
    /// weight stays over the feet.
    #[test]
    fn hips_go_back_as_the_body_goes_down() {
        let sk = own::skeleton();
        let weight = Weight::of(&sk).unwrap();
        let mut back = vec![];
        for much in [0.0, 0.2] {
            let mut flow = Flow::new(&sk).unwrap();
            let mut g = Globals::default();
            for f in 0..240 {
                let bow = 1.3 * own::smooth(f as f32 / 90.0);
                g = stands(&sk, bow, 0.3);
                let load = Some((g.pos[sk.find(&["Chest"]).unwrap()] + Vec3::new(0.0, -0.2, 0.35), much));
                flow.step(&sk, DT, &Holds { load, ..Holds::default() }, &mut g);
                assert!(f < 60 || flow.margin() > 0.0, "it falls at {f}: {}", flow.margin());
            }
            let c = weight.middle(&g);
            println!("load {much}: hips {:.3}, weight {:.3} ahead", g.pos[0].z, c.z);
            assert!(much > 0.0 || (-0.04..0.14).contains(&c.z));
            back.push(-g.pos[0].z);
        }
        assert!(back[0] > 0.02 && back[1] > back[0] + 0.02, "{back:?}");
    }

    /// Nobody holds that: far too much, far too far ahead.
    #[test]
    fn it_says_when_it_would_fall() {
        let sk = own::skeleton();
        let mut flow = Flow::new(&sk).unwrap();
        for _ in 0..120 {
            let mut g = stands(&sk, 0.0, 0.0);
            flow.step(&sk, DT, &Holds { load: Some((Vec3::new(0.0, 1.0, 1.5), 0.5)), ..Holds::default() }, &mut g);
        }
        println!("margin {}", flow.margin());
        assert!(flow.margin() < -0.05, "{}", flow.margin());
    }

    /// Hands that hold something stay on it whatever the body does, and let go without a jerk.
    #[test]
    fn hands_stay_on_what_they_hold() {
        let sk = own::skeleton();
        let mut flow = Flow::new(&sk).unwrap();
        let hand = sk.find(&["LeftHand"]).unwrap();
        let mut all = vec![];
        for f in 0..240 {
            let mut g = stands(&sk, if f < 40 { 0.0 } else { 0.5 }, 0.8);
            let to = g.pos[hand];
            let holds = Holds { hands: if (10..150).contains(&f) { [1.0, 0.0] } else { [0.0; 2] }, ..Holds::default() };
            flow.step(&sk, DT, &holds, &mut g);
            assert!(!(80..150).contains(&f) || g.pos[hand].distance(to) < 0.006, "{f}: {}", g.pos[hand].distance(to));
            all.push(g);
        }
        // (Let go it swings back in its own time.)
        let lets_go = change(&sk, &all[145..], "LeftArm");
        println!("lets go at {lets_go:.0} rad/s2");
        assert!(lets_go < 330.0);
    }

    /// Real movements one after the other: scooped, thrown, ducked, walked. The trunk never jolts.
    #[test]
    fn a_snowball_fight_runs_together() {
        let snow = |_: f32, _: f32, load: f32| 0.30 - 0.12 * (load * 1.6).min(1.0).powf(0.5);
        let mut worst = [[0.0; 4]; 2];
        for (k, flows) in [false, true].into_iter().enumerate() {
            let mut me = Thrower::new(Build::plain(1.75), Vec3::ZERO, 0.0, &snow, 2);
            let sk = me.build().sk.clone();
            let mut flow = Flow::new(&sk).unwrap();
            let mut now = Playing::default();
            let mut all = vec![];
            for f in 0..60 * 15 {
                match f {
                    60 => me.order(Order::Scoop),
                    330 => me.order(Order::Throw(Vec3::new(1.0, 1.2, 9.0))),
                    520 => me.order(Order::Duck),
                    700 => me.order(Order::Scoop),
                    _ => {}
                }
                let wish = Wish { velocity: if (450..520).contains(&f) { Vec3::Z * 0.8 } else { Vec3::ZERO }, ..Wish::default() };
                me.step(DT, &wish, &snow, &mut now);
                let mut g = now.wading.body.clone();
                if flows {
                    let treads = now.wading.treads;
                    let feet = treads.map(|t| if t.swings { 0.0 } else { t.load });
                    let stands = if treads.iter().any(|t| t.swings) { 0.0 } else { 1.0 };
                    flow.step(&sk, DT, &Holds { feet, stands, ..Holds::default() }, &mut g);
                }
                all.push(g);
            }
            worst[k] = ["Hips", "Spine1", "Chest", "Neck1"].map(|n| change(&sk, &all[5..], n));
        }
        println!("without {:.0?}, with {:.0?} rad/s2", worst[0], worst[1]);
        assert!(worst[1].iter().all(|w| *w < 100.0), "{worst:?}");
    }
}
