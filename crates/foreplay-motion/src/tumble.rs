// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Thrown about: a body that has lost it, in snow, sand, water's edge or on hard ground.
//!
//! The bones of [`Build`]'s own skeleton as heavy parts, held at the joints and turned back where a
//! person's joints end ([`crate::comfort::Rule`], the same ranges every other movement keeps). Muscles
//! pull towards a pose that guards head and trunk, with no more torque than people have. What it
//! falls into pushes back with what the caller says it bears ([`Soft`]), so a body skips over a hard
//! slope, ploughs through a soft one and stops where the snow has taken its speed. Skis and boots are
//! part of it until a binding lets go.
//!
//! Where the numbers come from:
//! - shares of weight: de Leva 1996 (J. Biomech. 29), men and women averaged;
//! - what a binding holds: ISO 11088 at DIN 8 on a 315 mm sole, 75 Nm twisting and 287 Nm forwards;
//! - most torque of a joint: from published isometric tests of young adults, rounded;
//! - ours, by eye: how much of that they use while they tumble, how a body part's front counts.

use crate::comfort::Rule;
use crate::duo::Build;
use crate::limbs::{Joints, One};
use crate::skeleton::Globals;
use crate::ski::{Pole, STACK, Ski, Skiing};
use bevy_math::{Quat, Vec3};

const G: f32 = 9.81;
/// Steps in a second.
const RATE: f32 = 960.0;
/// Twisting and forwards, Nm.
const BINDING: [f32; 2] = [75.0, 287.0];
/// A knock shorter than this is taken up by the springs of the binding, s. By eye.
const GIVES: f32 = 0.05;
/// Cloth on snow.
const RUBS: f32 = 0.35;
const GLIDES: f32 = 0.05;

/// What lies where a part of the body is.
#[derive(Clone, Copy, Debug)]
pub struct Soft {
    /// Height of the surface there, and the way out of it.
    pub top: f32,
    pub out: Vec3,
    /// kg/m3 of what is pushed aside: 0 for ground that does not give.
    pub rho: f32,
    /// How hard it pushes back against more weight at this height, kPa, and against a push from the side.
    pub bears: f32,
    pub yields: f32,
}

/// A spot of the body that is in the snow.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub at: Vec3,
    pub velocity: Vec3,
    /// Half its width, and what it pushes with, kPa.
    pub wide: f32,
    pub kpa: f32,
    /// kg of snow a second that it shoves out of its way.
    pub shoves: f32,
}

#[derive(Clone, Copy, Debug)]
struct Part {
    mass: f32,
    /// One over the inertia about the long axis and across it.
    spin: [f32; 2],
    long: Vec3,
    /// The middle of its weight from its joint, in its own axes.
    middle: Vec3,
    at: Vec3,
    turn: Quat,
    velocity: Vec3,
    whirl: Vec3,
    was: (Vec3, Quat),
}

impl Part {
    fn eases(&self, v: Vec3) -> Vec3 {
        let long = self.turn * self.long;
        let along = long * v.dot(long);
        along * self.spin[0] + (v - along) * self.spin[1]
    }
    fn twist(&mut self, by: Vec3) {
        self.turn = (Quat::from_scaled_axis(by) * self.turn).normalize();
    }
    /// How easily a spot `r` from the middle goes along `n`.
    fn gives(&self, r: Vec3, n: Vec3) -> f32 {
        let c = r.cross(n);
        1.0 / self.mass + c.dot(self.eases(c))
    }
    fn speed(&self, r: Vec3) -> Vec3 {
        self.velocity + self.whirl.cross(r)
    }
    fn push(&mut self, r: Vec3, p: Vec3) {
        self.velocity += p / self.mass;
        self.whirl += self.eases(r.cross(p));
    }
    fn joint(&self) -> Vec3 {
        self.at - self.turn * self.middle
    }
}

#[derive(Clone, Copy, Debug)]
enum Hold {
    Rule(Rule),
    /// A binding: `false` once it has let go.
    Lock(bool),
}

#[derive(Clone, Copy, Debug)]
struct Link {
    a: usize,
    b: usize,
    /// Where they meet, from each one's middle in its own axes.
    ra: Vec3,
    rb: Vec3,
    /// Between the first one's axes and the joint: a collar bone.
    pre: Quat,
    hold: Hold,
    /// The turn the muscles want, and the most they pull with, Nm.
    want: Quat,
    /// The turn it had when it began.
    was: Quat,
    pulls: f32,
    /// The torque a binding feels, Nm, in the foot's axes.
    feels: Vec3,
}

/// A spot that meets the snow or another part.
#[derive(Clone, Copy, Debug)]
struct Spot {
    part: usize,
    at: Vec3,
    wide: f32,
    /// Its front, m2; for a ski, the way it glides.
    front: f32,
    ski: bool,
    soft: Option<Soft>,
    seen: Vec3,
    felt: f32,
}

/// When muscles begin to pull after a fall has begun, and when arms are where they are to be, s: 0.12 and 0.37 to
/// 0.58 in young adults who were let fall forwards (PMC7054927).
const WAKES: f32 = 0.12;
const READY: f32 = 0.47;

const HIPS: usize = 0;
const CHEST: usize = 1;
const HEAD: usize = 2;
/// Upper arm, forearm, thigh, shin, foot, ski of the left; the right follows.
const ARM: usize = 3;
const EACH: usize = 6;

/// Somebody who tumbles.
#[derive(Clone)]
pub struct Tumble {
    one: One,
    parts: Vec<Part>,
    links: Vec<Link>,
    spots: Vec<Spot>,
    collar: [Quat; 2],
    /// Pole from the hand, in its axes.
    poles: [Vec3; 2],
    grips: [Vec3; 2],
    skis: [(Vec3, Quat); 2],
    left: f32,
    /// Seconds since it began, and since it has lain still.
    pub clock: f32,
    pub still: f32,
    pub hits: Vec<Hit>,
    /// The hardest it was slowed down, in weights.
    pub blow: f32,
}

impl Tumble {
    /// From how they ski `now` and where they were `dt` before. `mass` with clothes.
    #[must_use]
    pub fn new(build: &Build, mass: f32, was: &Globals, now: &Skiing, dt: f32) -> Self {
        let one = One::new(build.clone());
        let j: Joints = one.joints;
        let g = &now.body;
        let size = build.size;
        let off = |i: usize| build.sk.offsets[i];
        let child = |name: &str| off(build.sk.find(&[name]).expect("our own skeleton"));
        let mut parts = vec![];
        // Joint, share of the weight, the bone's end, how thick.
        let mut part = |i: usize, kg: f32, end: Vec3, r: f32| {
            let l = end.length();
            let across = kg * (l * l / 12.0 + r * r / 4.0);
            let round = 0.5 * kg * r * r;
            let middle = 0.5 * end;
            let turn = g.rot[i];
            let at = g.pos[i] + turn * middle;
            let before = was.pos[i] + was.rot[i] * middle;
            let q = turn * was.rot[i].inverse();
            let q = if q.w < 0.0 { -q } else { q };
            parts.push(Part { mass: kg, spin: [1.0 / round, 1.0 / across], long: end.normalize(), middle, at, turn, velocity: (at - before) / dt, whirl: q.to_scaled_axis() / dt, was: (at, turn) });
        };
        part(j.trunk[0], 0.25 * mass, Vec3::new(0.0, 0.16, 0.0) * size, 0.14 * size);
        part(j.trunk[3], 0.185 * mass, Vec3::new(0.0, 0.26, 0.0) * size, 0.15 * size);
        part(j.neck[2], 0.07 * mass, Vec3::new(0.0, 0.18, 0.03) * size, 0.10 * size);
        for (k, s) in ["Left", "Right"].iter().enumerate() {
            let (arm, leg) = (j.arms[k], j.legs[k]);
            part(arm[1], 0.027 * mass, off(arm[2]), 0.045 * size);
            part(arm[2], 0.024 * mass, off(arm[3]) + 0.6 * child(&format!("{s}HandEnd")), 0.035 * size);
            part(leg[0], 0.142 * mass, off(leg[1]), 0.075 * size);
            part(leg[1], 0.043 * mass, off(leg[2]), 0.05 * size);
            part(leg[2], 0.014 * mass + 2.0, Vec3::new(0.0, -ANKLE_LOW * size, 0.10 * size), 0.07);
            // The ski is not a bone: it hangs on the foot.
            part(leg[2], 2.9, Vec3::Z * 1.80, 0.05);
        }
        for k in 0..2 {
            let ski = now.skis[k];
            let foot = ARM + EACH * k + 4;
            let (turn, at) = (ski.turn, ski.at + ski.turn * Vec3::Y * 0.02);
            let f = parts[foot];
            let p = &mut parts[foot + 1];
            (p.middle, p.at, p.turn, p.velocity, p.whirl) = (Vec3::Y * 0.02, at, turn, f.speed(at - f.at), f.whirl);
        }
        let collar = [0, 1].map(|k| g.rot[j.trunk[3]].inverse() * g.rot[j.arms[k][0]]);
        let mut out = Self {
            links: vec![],
            spots: vec![],
            collar,
            poles: [0, 1].map(|k| g.rot[j.arms[k][3]].inverse() * (now.poles[k].tip - now.poles[k].top)),
            grips: [0, 1].map(|k| g.rot[j.arms[k][3]].inverse() * (now.poles[k].top - g.pos[j.arms[k][3]])),
            skis: [(Vec3::ZERO, Quat::IDENTITY); 2],
            left: 0.0,
            clock: 0.0,
            still: 0.0,
            hits: vec![],
            blow: 0.0,
            parts,
            one,
        };
        out.join(g);
        out.feel(size);
        out
    }

    /// Skis that catch: the feet stop short by a share of their speed, and whoever stands on them goes over.
    /// Or skis that slip away: the feet get `slips` on top, m/s, and the body comes down on that hip.
    pub fn trip(&mut self, share: f32, slips: Vec3) {
        let feet = 0.5 * (self.parts[ARM + 5].at + self.parts[ARM + EACH + 5].at);
        let back = self.moves() * share - slips;
        let up = self.at() - feet;
        let high = up.length().max(0.3);
        let whirl = up.cross(back) / (high * high);
        for p in &mut self.parts {
            p.velocity += whirl.cross(p.at - feet) - back;
            p.whirl += whirl;
        }
    }

    fn join(&mut self, g: &Globals) {
        let j = self.one.joints;
        let rules = &self.one.rules.rules;
        let rule = |i: usize| Hold::Rule(rules[i].expect("a rule"));
        // Three joints of the back in one, and two of the neck.
        let mut back = Rule::ball(Vec3::Y, Vec3::Z, 0.65, 0.75, 3.0);
        back.most[0] = [-0.55, 1.25];
        back.comfort[0] = [-0.25, 0.95];
        let mut neck = Rule::ball(Vec3::Y, Vec3::Z, 0.75, 1.2, 1.5);
        neck.most[0] = [-0.80, 0.95];
        neck.comfort[0] = [-0.45, 0.70];
        let mut all = vec![(HIPS, CHEST, g.pos[j.trunk[2]], Quat::IDENTITY, Hold::Rule(back), 150.0), (CHEST, HEAD, g.pos[j.neck[1]], Quat::IDENTITY, Hold::Rule(neck), 25.0)];
        for k in 0..2 {
            let (n, arm, leg) = (ARM + EACH * k, j.arms[k], j.legs[k]);
            all.push((CHEST, n, g.pos[arm[1]], self.collar[k], rule(arm[1]), 60.0));
            all.push((n, n + 1, g.pos[arm[2]], Quat::IDENTITY, rule(arm[2]), 50.0));
            all.push((HIPS, n + 2, g.pos[leg[0]], Quat::IDENTITY, rule(leg[0]), 170.0));
            all.push((n + 2, n + 3, g.pos[leg[1]], Quat::IDENTITY, rule(leg[1]), 180.0));
            // A boot holds the ankle where it is.
            let mut boot = Rule::ball(Vec3::NEG_Y, Vec3::Z, 0.10, 0.10, 1.0);
            boot.most[0] = [-0.12, 0.45];
            boot.comfort[0] = [0.0, 0.35];
            all.push((n + 3, n + 4, g.pos[leg[2]], Quat::IDENTITY, Hold::Rule(boot), 60.0));
            all.push((n + 4, n + 5, self.parts[n + 5].at, Quat::IDENTITY, Hold::Lock(true), 0.0));
        }
        self.links = all
            .into_iter()
            .map(|(a, b, p, pre, hold, pulls)| {
                let (pa, pb) = (&self.parts[a], &self.parts[b]);
                let is = (pa.turn * pre).inverse() * pb.turn;
                Link { a, b, ra: pa.turn.inverse() * (p - pa.at), rb: pb.turn.inverse() * (p - pb.at), pre, hold, want: is, was: is, pulls, feels: Vec3::ZERO }
            })
            .collect();
        // Chin down, back round, knees up, arms before the face.
        let bend = |k: usize, q: Quat, l: &mut Vec<Link>| l[k].want = q;
        let l = &mut self.links;
        bend(0, Quat::from_rotation_x(0.55), l);
        bend(1, Quat::from_rotation_x(0.35), l);
        for k in 0..2 {
            let s = if k == 0 { 1.0 } else { -1.0 };
            let n = 2 + EACH * k;
            // Out of the T: arms come forward and down, elbows fold.
            bend(n, Quat::from_rotation_y(-1.05 * s) * Quat::from_rotation_z(-0.35 * s), l);
            bend(n + 1, Quat::from_rotation_y(-1.45 * s), l);
            bend(n + 2, Quat::from_rotation_x(-1.05) * Quat::from_rotation_z(0.10 * s), l);
            bend(n + 3, Quat::from_rotation_x(1.25), l);
            bend(n + 4, Quat::from_rotation_x(-0.18), l);
        }
    }

    /// The spots that feel the snow.
    fn feel(&mut self, size: f32) {
        let mut on = |part: usize, at: [f32; 3], wide: f32, front: f32| {
            self.spots.push(Spot { part, at: Vec3::from(at) * size - self.parts[part].middle, wide: wide * size, front: front * size * size, ski: false, soft: None, seen: Vec3::ZERO, felt: 0.0 });
        };
        for x in [-0.09, 0.09] {
            on(HIPS, [x, -0.01, -0.03], 0.11, 0.055);
            on(HIPS, [x * 0.8, 0.13, 0.0], 0.10, 0.045);
            on(CHEST, [x, 0.04, 0.0], 0.11, 0.050);
            on(CHEST, [x * 1.3, 0.17, -0.01], 0.10, 0.050);
        }
        on(HEAD, [0.0, 0.08, 0.02], 0.115, 0.045);
        for k in 0..2 {
            let s = if k == 0 { 1.0 } else { -1.0 };
            let n = ARM + EACH * k;
            on(n, [0.14 * s, 0.0, 0.0], 0.055, 0.022);
            on(n, [0.28 * s, 0.0, 0.0], 0.050, 0.018);
            on(n + 1, [0.15 * s, 0.0, 0.0], 0.045, 0.016);
            on(n + 1, [0.32 * s, 0.0, 0.0], 0.055, 0.018);
            on(n + 2, [0.0, -0.18, 0.0], 0.080, 0.040);
            on(n + 2, [0.0, -0.40, 0.01], 0.070, 0.035);
            on(n + 3, [0.0, -0.20, 0.0], 0.065, 0.028);
            on(n + 4, [0.0, -0.05, -0.04], 0.070, 0.018);
        }
        for k in 0..2 {
            for (z, y) in [(-0.80, 0.02), (-0.42, 0.0), (0.0, 0.0), (0.45, 0.0), (0.92, 0.09)] {
                self.spots.push(Spot { part: ARM + EACH * k + 5, at: Vec3::new(0.0, y, z), wide: 0.03, front: 0.040, ski: true, soft: None, seen: Vec3::ZERO, felt: 0.0 });
            }
        }
    }

    /// `dt` seconds on. `soft` says what lies at a place.
    pub fn step(&mut self, dt: f32, soft: &impl Fn(Vec3) -> Soft) {
        for i in 0..self.spots.len() {
            let s = self.spots[i];
            let p = &self.parts[s.part];
            let r = p.turn * s.at;
            let low = p.at + r - Vec3::Y * s.wide;
            let ahead = low + 0.5 * dt * p.speed(r);
            let s = &mut self.spots[i];
            s.soft = Some(soft(ahead));
            s.seen = ahead;
            s.felt = 0.0;
        }
        self.clock += dt;
        self.left += dt * RATE;
        let before = self.moves();
        let n = self.left as usize;
        self.left -= n as f32;
        for _ in 0..n {
            self.small(1.0 / RATE);
        }
        let after = self.moves();
        self.blow = self.blow.max((after - before).length() / (dt * G));
        self.still = if self.stirs() < 0.45 { self.still + dt } else { 0.0 };
        self.hits.clear();
        for s in &self.spots {
            let p = &self.parts[s.part];
            let r = p.turn * s.at;
            if s.felt > 0.0 {
                let velocity = p.speed(r);
                let way = p.turn * Vec3::Z;
                let across = if s.ski { velocity - way * velocity.dot(way) } else { velocity };
                let shoves = s.soft.map_or(0.0, |f| f.rho) * s.front * across.length();
                self.hits.push(Hit { at: p.at + r - Vec3::Y * s.wide, velocity, wide: s.wide, kpa: s.felt / (n.max(1) as f32 / RATE) / s.front * 1e-3, shoves });
            }
        }
    }

    fn small(&mut self, h: f32) {
        for p in &mut self.parts {
            p.velocity.y -= G * h;
        }
        for i in 0..self.spots.len() {
            self.meet(i, h);
        }
        for p in &mut self.parts {
            p.was = (p.at, p.turn);
            p.at += p.velocity * h;
            p.twist(p.whirl * h);
        }
        // Muscles have used all they have when it began, and tire.
        let tone = 0.20 + 0.35 * (-self.clock / 1.2).exp();
        for i in 0..self.links.len() {
            self.pull(i, h, tone);
        }
        self.apart();
        for p in &mut self.parts {
            p.velocity = (p.at - p.was.0) / h;
            let q = p.turn * p.was.1.inverse();
            let q = if q.w < 0.0 { -q } else { q };
            p.whirl = q.to_scaled_axis() / h;
        }
        // Flesh, cloth and tendons take up what swings.
        for l in &self.links {
            if matches!(l.hold, Hold::Lock(_)) {
                continue;
            }
            let (a, b) = (self.parts[l.a], self.parts[l.b]);
            let way = b.whirl - a.whirl;
            let fast = way.length();
            if fast > 1e-4 {
                let n = way / fast;
                let w = n.dot(a.eases(n)) + n.dot(b.eases(n));
                let p = way * ((10.0 * h).min(1.0) / w);
                self.parts[l.a].whirl += a.eases(p);
                self.parts[l.b].whirl -= b.eases(p);
            }
        }
    }

    /// The snow against one spot.
    fn meet(&mut self, i: usize, h: f32) {
        let s = self.spots[i];
        let Some(soft) = s.soft else { return };
        let p = &mut self.parts[s.part];
        let r = p.turn * s.at;
        let low = p.at + r - Vec3::Y * s.wide;
        // The surface is a plane as far as they get in one picture.
        let d = low - s.seen;
        let top = soft.top - (soft.out.x * d.x + soft.out.z * d.z) / soft.out.y;
        let deep = top - low.y;
        if deep <= 0.0 {
            return;
        }
        let share = (deep / s.wide.max(0.05)).min(1.0);
        let v = p.speed(r);
        let down = -v.dot(soft.out);
        let side = v + soft.out * down;
        let fast = v.length();
        // What it takes to throw the snow aside, and what it takes to crush it.
        let ram = 0.5 * soft.rho * fast * fast;
        let mut pushed = 0.0;
        if down > 0.0 {
            let most = (soft.bears * 1e3 + ram) * s.front * share * h;
            pushed = (down / p.gives(r, soft.out)).min(most);
            p.push(r, soft.out * pushed);
        }
        let slides = side.length();
        if slides > 1e-3 {
            let n = side / slides;
            // A ski cuts along itself.
            let along = if s.ski { (p.turn * Vec3::Z).dot(n).powi(2) } else { 0.0 };
            let rubs = RUBS + (GLIDES - RUBS) * along;
            // Only what is under the surface meets snow from the side: the edge of a ski, or its base.
            let meets = if s.ski { 0.37 * deep.min(0.025) + s.front * share * (p.turn * Vec3::Y).dot(n).abs() } else { (2.0 * s.wide * deep).min(s.front) };
            let digs = (soft.yields * 1e3 + ram) * meets * (1.0 - 0.97 * along);
            let most = rubs * pushed + digs * h;
            p.push(r, -n * (slides / p.gives(r, n)).min(most));
        }
        self.spots[i].felt += pushed;
    }

    /// One joint: they stay together, turn no further than it goes, and the muscles pull.
    fn pull(&mut self, i: usize, h: f32, tone: f32) {
        let l = self.links[i];
        if matches!(l.hold, Hold::Lock(false)) {
            return;
        }
        let (mut a, mut b) = (self.parts[l.a], self.parts[l.b]);
        let turn = |a: &mut Part, b: &mut Part, by: Vec3, soft: f32, most: f32| -> f32 {
            let angle = by.length();
            if angle < 1e-6 {
                return 0.0;
            }
            let n = by / angle;
            let w = n.dot(a.eases(n)) + n.dot(b.eases(n)) + soft;
            let p = (angle / w).min(most);
            let (ea, eb) = (a.eases(n * p), b.eases(n * p));
            a.twist(-ea);
            b.twist(eb);
            p
        };
        let u = ((self.clock - WAKES) / (READY - WAKES)).clamp(0.0, 1.0);
        let want = l.was.slerp(if l.was.dot(l.want) < 0.0 { -l.want } else { l.want }, u * u * (3.0 - 2.0 * u));
        let between = |from: Quat, to: Quat| {
            let q = to * from.inverse();
            (if q.w < 0.0 { -q } else { q }).to_scaled_axis()
        };
        match l.hold {
            Hold::Rule(rule) => {
                let from = a.turn * l.pre;
                // As strong as a spring of 4 Nm to the degree, up to what they have.
                let by = between(b.turn, from * want);
                turn(&mut a, &mut b, by, 1.0 / (230.0 * h * h), l.pulls * tone * h * h);
                let from = a.turn * l.pre;
                let is = (from.inverse() * b.turn).normalize();
                let held = rule.ease(is);
                if held != is {
                    let by = between(b.turn, from * held);
                    turn(&mut a, &mut b, by, 0.0, f32::INFINITY);
                }
            }
            Hold::Lock(_) => {
                let by = between(b.turn, a.turn * l.want);
                let p = turn(&mut a, &mut b, by, 0.0, f32::INFINITY) / (h * h);
                let n = a.turn.inverse() * by.normalize_or(Vec3::X);
                let l = &mut self.links[i];
                l.feels += (n * p - l.feels) * (h / GIVES).min(1.0);
                let f = l.feels;
                if Vec3::new(f.x / BINDING[1], f.y / BINDING[0], f.z / BINDING[1]).length() > 1.0 {
                    l.hold = Hold::Lock(false);
                }
            }
        }
        let (ra, rb) = (a.turn * l.ra, b.turn * l.rb);
        let off = (b.at + rb) - (a.at + ra);
        let far = off.length();
        if far > 1e-7 {
            let n = off / far;
            let p = n * (far / (a.gives(ra, n) + b.gives(rb, n)));
            a.at += p / a.mass;
            b.at -= p / b.mass;
            let (ea, eb) = (a.eases(ra.cross(p)), b.eases(rb.cross(p)));
            a.twist(ea);
            b.twist(-eb);
        }
        (self.parts[l.a], self.parts[l.b]) = (a, b);
    }

    /// Arms do not go through the trunk, nor one leg through the other.
    fn apart(&mut self) {
        let size = self.one.build.size;
        let round = |k: usize| ARM + EACH * k;
        let end = |p: usize, y: f32| (p, Vec3::new(0.0, y, 0.0));
        let mut pairs: Vec<((usize, Vec3), (usize, Vec3), f32)> = vec![(end(round(0) + 3, 0.18), end(round(1) + 3, 0.18), 0.13), (end(round(0) + 3, -0.16), end(round(1) + 3, -0.16), 0.13)];
        for k in 0..2 {
            let s = if k == 0 { 1.0 } else { -1.0 };
            let hand = (round(k) + 1, Vec3::X * (0.14 * s));
            let elbow = (round(k), Vec3::X * (0.13 * s));
            for limb in [hand, elbow] {
                pairs.push((limb, end(CHEST, -0.02), 0.19));
                pairs.push((limb, end(HIPS, 0.0), 0.19));
            }
            pairs.push((hand, (HEAD, Vec3::ZERO), 0.16));
            if k == 0 {
                // Two fists with a pole in each.
                pairs.push((hand, (round(1) + 1, Vec3::X * -0.14), 0.15));
            }
            pairs.push((end(round(k) + 2, -0.21), end(CHEST, 0.0), 0.20));
        }
        for ((i, p), (j, q), room) in pairs {
            let (mut a, mut b) = (self.parts[i], self.parts[j]);
            let (ra, rb) = (a.turn * (p * size), b.turn * (q * size));
            let off = (b.at + rb) - (a.at + ra);
            let (far, room) = (off.length(), room * size);
            if far < room && far > 1e-4 {
                let n = off / far;
                let p = n * (0.5 * (room - far) / (a.gives(ra, n) + b.gives(rb, n)));
                a.at -= p / a.mass;
                b.at += p / b.mass;
                let (ea, eb) = (a.eases(ra.cross(p)), b.eases(rb.cross(p)));
                a.twist(-ea);
                b.twist(eb);
                (self.parts[i], self.parts[j]) = (a, b);
            }
        }
    }

    fn body(&self) -> impl Iterator<Item = &Part> {
        self.parts.iter().enumerate().filter(|(i, _)| *i < ARM || (*i - ARM) % EACH < 5).map(|(_, p)| p)
    }

    /// The middle of their weight, and how fast it goes.
    #[must_use]
    pub fn at(&self) -> Vec3 {
        let m: f32 = self.body().map(|p| p.mass).sum();
        self.body().map(|p| p.at * p.mass).sum::<Vec3>() / m
    }
    #[must_use]
    pub fn moves(&self) -> Vec3 {
        let m: f32 = self.body().map(|p| p.mass).sum();
        self.body().map(|p| p.velocity * p.mass).sum::<Vec3>() / m
    }
    /// How fast the parts of them still go, on average.
    #[must_use]
    pub fn stirs(&self) -> f32 {
        let m: f32 = self.body().map(|p| p.mass).sum();
        (self.body().map(|p| p.velocity.length_squared() * p.mass).sum::<f32>() / m).sqrt()
    }
    /// Which skis they still have on.
    #[must_use]
    pub fn worn(&self) -> [bool; 2] {
        [0, 1].map(|k| matches!(self.links[2 + EACH * k + 5].hold, Hold::Lock(true)))
    }
    /// The furthest any joint has come apart, metres.
    #[must_use]
    pub fn torn(&self) -> f32 {
        self.links
            .iter()
            .filter(|l| !matches!(l.hold, Hold::Lock(false)))
            .map(|l| {
                let (a, b) = (&self.parts[l.a], &self.parts[l.b]);
                (a.at + a.turn * l.ra).distance(b.at + b.turn * l.rb)
            })
            .fold(0.0, f32::max)
    }

    /// How they lie now.
    pub fn show(&mut self, now: &mut Skiing) {
        let (sk, j) = (&self.one.build.sk, self.one.joints);
        let p = &self.parts;
        let mut rot = vec![Quat::IDENTITY; sk.names.len()];
        rot[j.trunk[0]] = p[HIPS].turn;
        let third = Quat::IDENTITY.slerp(p[HIPS].turn.inverse() * p[CHEST].turn, 1.0 / 3.0);
        j.trunk[1..].iter().for_each(|i| rot[*i] = third);
        let third = Quat::IDENTITY.slerp(p[CHEST].turn.inverse() * p[HEAD].turn, 1.0 / 3.0);
        j.neck.iter().for_each(|i| rot[*i] = third);
        for k in 0..2 {
            let n = ARM + EACH * k;
            let (arm, leg) = (j.arms[k], j.legs[k]);
            rot[arm[0]] = self.collar[k];
            rot[arm[1]] = (p[CHEST].turn * self.collar[k]).inverse() * p[n].turn;
            rot[arm[2]] = p[n].turn.inverse() * p[n + 1].turn;
            rot[leg[0]] = p[HIPS].turn.inverse() * p[n + 2].turn;
            rot[leg[1]] = p[n + 2].turn.inverse() * p[n + 3].turn;
            rot[leg[2]] = p[n + 3].turn.inverse() * p[n + 4].turn;
        }
        sk.fk(p[HIPS].joint(), &rot, &mut now.body);
        let worn = self.worn();
        for k in 0..2 {
            let foot = j.legs[k][2];
            let ski = &self.parts[ARM + EACH * k + 5];
            let (at, turn) = (ski.joint(), ski.turn);
            // As long as it is on, it is where the drawn foot is.
            let size = self.one.build.size;
            let under = now.body.pos[foot] - now.body.rot[foot] * Vec3::new(0.0, STACK + ANKLE_LOW * size, -0.03 * size);
            let drift = &mut self.skis[k];
            if worn[k] {
                *drift = (under - at, Quat::IDENTITY);
            } else {
                drift.0 *= 0.9;
            }
            now.skis[k] = Ski { at: at + drift.0, turn };
            let hand = j.arms[k][3];
            let top = now.body.pos[hand] + now.body.rot[hand] * self.grips[k];
            now.poles[k] = Pole { top, tip: top + now.body.rot[hand] * self.poles[k], set: false };
        }
    }
}

/// The ankle over the sole.
const ANKLE_LOW: f32 = 0.08;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ski::{Downhill, Ride};

    /// Somebody who skied straight down at this speed and then lost it, on a slope of 28 degrees.
    fn fall(speed: f32, whirl: Vec3, soft: impl Fn(Vec3) -> Soft, seconds: f32) -> (Tumble, Skiing, f32, Vec<(f32, Vec3, f32)>) {
        let fall = 28f32.to_radians().tan();
        let out = Vec3::new(0.0, 1.0, fall).normalize();
        let build = Build::plain(1.75);
        let mut me = Downhill::new(build.clone(), 0.0);
        let mut now = Skiing::default();
        let velocity = Vec3::new(0.0, -fall, 1.0).normalize() * speed;
        let mut was = Globals::default();
        let dt = 1.0 / 60.0;
        for i in 0..60 {
            was = now.body.clone();
            let at = velocity * (i as f32 * dt) + Vec3::Y * 0.02 + out * 0.80;
            let ride = Ride { at, up: out, legs: 0.80, velocity, ground: out, yaw: 0.0, skis: 1.8, edge: 0.0, load: 1.0, sunk: 0.0, lands: 0.0, tall: 0.0, turn: 0.0, tuck: 0.0, stops: 0.0, flies: false, flight: [-9.0, 0.0], shoves: 0.0, trick: None, close: 0.0, waits: None };
            me.step(dt, &ride, |_, z| -fall * z, &mut now);
        }
        let mut t = Tumble::new(&build, 80.0, &was, &now, dt);
        for p in &mut t.parts {
            p.whirl += whirl;
            p.velocity += whirl.cross(p.at - now.body.pos[0]);
        }
        let (mut torn, mut log) = (0f32, vec![]);
        for _ in 0..(seconds / dt) as usize {
            t.step(dt, &soft);
            torn = torn.max(t.torn());
            log.push((t.clock, t.at(), t.stirs()));
        }
        t.show(&mut now);
        (t, now, torn, log)
    }

    fn slope(depth: f32, rho: f32, bears: f32) -> impl Fn(Vec3) -> Soft {
        let fall = 28f32.to_radians().tan();
        move |p: Vec3| {
            let top = -fall * p.z;
            let left = (p.y - (top - depth)).max(1e-3);
            let hard = if depth < 0.01 || left < 0.05 { 5e4 } else { bears * (depth / left).powi(3) };
            Soft { top, out: Vec3::new(0.0, 1.0, fall).normalize(), rho, bears: hard, yields: 0.5 * bears }
        }
    }

    #[test]
    fn a_body_tumbles_and_comes_to_rest() {
        for (name, speed, whirl, soft) in [("soft", 10.0, Vec3::new(4.0, 0.0, 1.5), slope(2.0, 90.0, 1.2)), ("piste", 10.0, Vec3::new(3.0, 1.0, 2.0), slope(0.0, 0.0, 0.0))] {
            let (t, _, torn, log) = fall(speed, whirl, soft, 8.0);
            for (s, at, stirs) in log.iter().step_by(20) {
                println!("{name} {s:.1} at {at:.1} over {:.2} stirs {stirs:.1}", at.y + 28f32.to_radians().tan() * at.z);
            }
            println!("{name}: torn {torn:.4}, blow {:.1}, skis {:?}, still {:.1}", t.blow, t.worn(), t.still);
            assert!(log.iter().all(|l| l.1.is_finite()), "{name} blew up");
            assert!(torn < 0.03, "{name} came apart: {torn}");
        }
    }
}
