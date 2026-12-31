//! The other players: they take real snow from behind real walls, throw it at whoever is
//! nearest, and get plastered. A port of the browser page's fight: three rivals, each with a few
//! places to hide, who scoop, hide, aim, throw and move on.
use super::arms::Thrown;
use super::balls::{Balls, lob};
use super::body::Body;
use super::folk::Actor;
use super::{Event, c3};
use crate::util::{Rng, clamp, lerp, smooth};
use crate::volume::Mesh;
use crate::{Snow, v3};
use bevy_math::{IVec2, Quat, Vec2, Vec3};
use foreplay_motion::duo::Build;
use foreplay_motion::snowball::Order;
use foreplay_motion::wade::Wish;

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::f32::consts::TAU;

const UP: Vec3 = Vec3::Y;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Level {
    Easy,
    #[default]
    Normal,
    Hard,
}
struct Skill {
    /// aim error, radians
    err: f32,
    /// time spent aiming
    aim: f32,
    /// throwing speed
    sp: f32,
    /// how much of the target's motion is led
    lead: f32,
    /// time a scoop takes
    scoop: f32,
    /// how hard the walker is hurt
    hurt: f32,
}
impl Level {
    fn skill(self) -> Skill {
        match self {
            Level::Easy => Skill {
                err: 0.085,
                aim: 1.0,
                sp: 13.0,
                lead: 0.4,
                scoop: 1.5,
                hurt: 0.7,
            },
            Level::Normal => Skill {
                err: 0.042,
                aim: 0.62,
                sp: 16.0,
                lead: 0.85,
                scoop: 1.05,
                hurt: 1.0,
            },
            Level::Hard => Skill {
                err: 0.018,
                aim: 0.34,
                sp: 19.5,
                lead: 1.0,
                scoop: 0.75,
                hurt: 1.2,
            },
        }
    }
    pub fn parse(s: &str) -> Option<Level> {
        match s {
            "easy" => Some(Level::Easy),
            "normal" => Some(Level::Normal),
            "hard" => Some(Level::Hard),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Level::Easy => "easy",
            Level::Normal => "normal",
            Level::Hard => "hard",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum St {
    Move,
    Scoop,
    Hide,
    Aim,
    Throw,
    Down,
}

/// Someone who can be aimed at: the walker first, then the rivals.
#[derive(Clone, Copy, Debug)]
pub struct Mark {
    pub pos: Vec2,
    pub vel: Vec2,
    pub chest: Vec3,
    pub alive: bool,
}
impl Mark {
    pub fn of(b: &Body, alive: bool) -> Mark {
        Mark {
            pos: b.pos,
            vel: b.vel,
            chest: b.joints[1].lerp(b.joints[2], 0.2),
            alive,
        }
    }
}
/// Where a body can be hit: head, chest, hips and knees.
pub fn targets(b: &Body) -> [(Vec3, f32); 5] {
    let j = &b.joints;
    [
        (j[2] + UP * 0.06, 0.15),
        (j[1].lerp(j[2], 0.2), 0.21),
        (j[0], 0.19),
        (j[3], 0.10),
        (j[4], 0.10),
    ]
}

#[derive(Debug)]
pub struct Fighter {
    pub name: &'static str,
    pub coat: Vec3,
    pub knit: Vec3,
    covers: &'static [(f32, f32)],
    ci: usize,
    pub body: Body,
    pub warm: f32,
    pub score: u32,
    pub alive: bool,
    st: St,
    t: f32,
    did: bool,
    wait: f32,
    /// a ball in the right hand, and how heavy
    pub armed: bool,
    pub kg: f32,
    tg: Option<usize>,
    /// where the one aimed at stands
    aim: Option<Vec2>,
    push: Vec3,
    stag: f32,
    lean: f32,
    crouch: f32,
    /// somebody finished plays this rival: how they are built, and their body while they are here
    pub build: Option<Build>,
    pub actor: Option<Actor>,
    /// how far beside the target this throw goes
    miss: Vec3,
    /// the corners still to turn on the way to the next cover, the nearest last
    way: Vec<Vec2>,
    /// how far from that cover they stand, for snow nobody has dug in yet
    beside: Vec2,
}
/// What keeps feet out of walls: how far, for a place and how much room it needs.
type Push<'a> = &'a dyn Fn(&Snow, Vec2, f32) -> Vec2;

/// How crooked somebody stands there, in metres from the lowest to the highest snow under them.
fn uneven(s: &Snow, p: Vec2) -> f32 {
    let (low, high) = (0..16)
        .map(|k| p + Vec2::from_angle(k as f32 * TAU / 8.0) * if k < 8 { 0.12 } else { 0.24 })
        .map(|q| s.f.surf(q.x, q.y))
        .fold((f32::MAX, f32::MIN), |(a, b), y| (a.min(y), b.max(y)));
    high - low
}

/// The way on foot around the walls, corner by corner, the last one first.
fn way(s: &Snow, push: Push, from: Vec2, to: Vec2) -> Vec<Vec2> {
    const STEP: f32 = 0.25;
    // room for a stride to each side
    let free = |p: Vec2| push(s, p, 0.1) == Vec2::ZERO && (0..8).all(|k| push(s, p + 0.32 * Vec2::from_angle(k as f32 * TAU / 8.0), 0.1) == Vec2::ZERO);
    let clear = |a: Vec2, b: Vec2| {
        let n = (a.distance(b) / 0.12).ceil().max(1.0);
        (1..n as u32).map(|k| a.lerp(b, k as f32 / n)).all(free)
    };
    if clear(from, to) {
        return vec![to];
    }
    let (low, high) = (from.min(to) - 5.0, from.max(to) + 5.0);
    let size = ((high - low) / STEP).ceil().as_ivec2() + 1;
    let place = |c: IVec2| low + c.as_vec2() * STEP;
    let index = |c: IVec2| (c.y * size.x + c.x) as usize;
    let (start, end) = (((from - low) / STEP).round().as_ivec2(), ((to - low) / STEP).round().as_ivec2());
    let mut best = vec![(f32::MAX, start); (size.x * size.y) as usize];
    best[index(start)].0 = 0.0;
    // lengths in millimetres, which have an order
    let mut open = BinaryHeap::from([(Reverse(0), start.to_array())]);
    while let Some((_, c)) = open.pop() {
        let c = IVec2::from(c);
        if c == end {
            break;
        }
        for d in (0..9).filter(|k| *k != 4).map(|k| IVec2::new(k % 3 - 1, k / 3 - 1)) {
            let n = c + d;
            if n.cmplt(IVec2::ZERO).any() || n.cmpge(size).any() {
                continue;
            }
            let far = best[index(c)].0 + STEP * d.as_vec2().length();
            if far < best[index(n)].0 && (n == end || free(place(n))) {
                best[index(n)] = (far, c);
                open.push((Reverse(((far + place(n).distance(to)) * 1000.0) as u32), n.to_array()));
            }
        }
    }
    let mut out = vec![to];
    if best[index(end)].0 == f32::MAX {
        return out;
    }
    let (mut c, mut last) = (end, to);
    while c != start {
        let next = best[index(c)].1;
        if next != start && !clear(last, place(next)) {
            last = place(c);
            out.push(last);
        }
        c = next;
    }
    out
}
impl Fighter {
    fn new(name: &'static str, coat: Vec3, knit: Vec3, covers: &'static [(f32, f32)]) -> Self {
        Fighter {
            name,
            coat,
            knit,
            covers,
            ci: 0,
            body: Body::new(),
            warm: 100.0,
            score: 0,
            alive: true,
            st: St::Scoop,
            t: 0.0,
            did: false,
            wait: 0.0,
            armed: false,
            kg: 0.0,
            tg: None,
            aim: None,
            push: Vec3::ZERO,
            stag: 0.0,
            lean: 0.0,
            crouch: 0.0,
            build: None,
            actor: None,
            miss: Vec3::ZERO,
            way: Vec::new(),
            beside: Vec2::ZERO,
        }
    }
    /// What they are doing, in words.
    pub fn doing(&self) -> String {
        format!("{:?}", self.st)
    }
    fn go(&mut self, st: St) {
        (self.st, self.t, self.did) = (st, 0.0, false);
        self.way.clear();
    }
    /// Which way to walk now to get to `to`, around the walls, and how far that is still.
    fn onward(&mut self, s: &Snow, push: Push, to: Vec2) -> (Vec2, f32) {
        let at = self.body.pos;
        if self.way.is_empty() {
            self.way = way(s, push, at, to);
        }
        while self.way.len() > 1 && self.way.last().is_some_and(|p| p.distance(at) < 0.3) {
            self.way.pop();
        }
        let next = self.way.last().map_or(to, |p| *p);
        let far = at.distance(next) + self.way.windows(2).map(|w| w[0].distance(w[1])).sum::<f32>();
        ((next - at).normalize_or_zero(), far)
    }
    fn spawn(&mut self, s: &mut Snow, i: usize, rng: &mut Rng) {
        self.ci = i % self.covers.len();
        self.beside = Vec2::ZERO;
        let c = self.covers[self.ci];
        let mut quiet = Vec::new();
        self.body
            .stand_at(s, Vec2::new(c.0, c.1), rng.f() * 6.0, &mut quiet);
        if let Some(build) = &self.build {
            // facing the middle of the clearing
            let a = Actor::new(build.clone(), self.body.pos, (-c.0).atan2(-c.1), s, i as u32 + 3);
            a.show_in(&mut self.body, 1.0);
            self.actor = Some(a);
        }
        (self.warm, self.alive) = (100.0, true);
        (self.push, self.stag) = (Vec3::ZERO, 0.0);
        self.go(St::Scoop);
    }
    /// Where the one this rival aims at stands.
    pub fn target_pos(&self) -> Option<Vec2> {
        self.aim
    }
    /// Where the ball in the right hand is.
    pub fn ball_at(&self) -> Vec3 {
        self.body.hands[0]
    }
    /// The held ball breaks where it is: dropped, or its thrower knocked down.
    fn drop_ball(&mut self, s: &mut Snow) {
        // also what is scooped and not pressed yet
        if self.kg > 0.0 {
            s.burst(
                c3(self.ball_at()),
                v3(0.0, 0.3, 0.0),
                self.kg,
                0.05,
                0.8,
                190.0,
                c3(UP),
            );
        }
        (self.armed, self.kg) = (false, 0.0);
        if let Some(a) = &mut self.actor {
            a.me.drop_ball();
        }
    }
    fn target(&mut self, me: usize, marks: &[Mark], rng: &mut Rng) -> Option<usize> {
        let at = self.body.pos;
        let mut best = (None, -9.0);
        for (j, m) in marks.iter().enumerate() {
            if j == me || !m.alive {
                continue;
            }
            let sc = -m.pos.distance(at) * 0.10
                + if j == 0 { 1.1 } else { 0.0 }
                + if Some(j) == self.tg { 0.5 } else { 0.0 }
                + rng.f() * 0.6;
            if sc > best.1 {
                best = (Some(j), sc);
            }
        }
        best.0
    }
    /// Decide and act for `dt`. Returns where the feet should go; the caller keeps them out of
    /// walls and hands it to `settle`.
    #[allow(clippy::too_many_arguments)]
    fn think(
        &mut self,
        s: &mut Snow,
        balls: &mut Balls,
        ball: &Mesh,
        me: usize,
        marks: &[Mark],
        lv: &Skill,
        rng: &mut Rng,
        eye: Vec3,
        dt: f32,
        push: Push,
        out: &mut Vec<Event>,
    ) -> (Vec2, f32) {
        self.t += dt;
        let t = self.t;
        self.stag = (self.stag - dt).max(0.0);
        struct B {
            pos: Vec2,
            yaw: f32,
            joints: [Vec3; 7],
        }
        let b = B {
            pos: self.body.pos,
            yaw: self.body.yaw,
            joints: self.body.joints,
        };
        let mut vel = Vec2::ZERO;
        let mut yaw = b.yaw;
        let (mut cr, mut lean) = (0.0, 0.04);
        if self.tg.is_none_or(|j| !marks[j].alive) || rng.f() < dt * 0.25 {
            self.tg = self.target(me, marks, rng);
        }
        let tp = self.tg.map_or(Vec2::ZERO, |j| marks[j].pos);
        self.aim = self.tg.map(|j| marks[j].pos);
        let face = (tp.x - b.pos.x).atan2(tp.y - b.pos.y);
        let f = Vec3::new(b.yaw.sin(), 0.0, b.yaw.cos());
        let rt = Vec3::new(-f.z, 0.0, f.x);
        let (chest, head) = (b.joints[1], b.joints[2]);
        let mut reach = [None, None];
        let down_pole = -f * 0.8 - UP * 0.8 + rt * 0.6;
        match self.st {
            St::Move => {
                let c = self.covers[self.ci];
                let d = Vec2::new(c.0, c.1) - b.pos;
                if d.length() < 0.25 {
                    self.go(if self.armed { St::Hide } else { St::Scoop });
                } else {
                    let deep = clamp(s.f.depth(b.pos.x, b.pos.y) / 0.4, 0.0, 1.0);
                    let (on, _) = self.onward(s, push, b.pos + d);
                    vel = on * (3.4 / (1.0 + 1.1 * deep));
                    yaw = on.x.atan2(on.y);
                    lean = 0.16;
                    if t > 7.0 {
                        self.ci = (self.ci + 1) % self.covers.len();
                        self.beside = Vec2::ZERO;
                        self.go(St::Move);
                    }
                }
            }
            St::Scoop => {
                let k = t / lv.scoop;
                yaw = face;
                cr = smooth(0.0, 0.25, k) * 0.85;
                lean = 0.5 * smooth(0.05, 0.3, k) * (1.0 - smooth(0.55, 0.8, k));
                let mut g = Vec3::new(b.pos.x, 0.0, b.pos.y) + f * 0.42 + rt * 0.10;
                g.y = s.f.surf(g.x, g.z);
                let up = smooth(0.5, 0.75, k);
                let lift = (1.0 - up) * lerp(0.10, -0.06, smooth(0.2, 0.45, k));
                let r = g.lerp(chest + f * 0.30 + rt * 0.05, up) + UP * lift;
                let l =
                    (g - rt * 0.2).lerp(chest + f * 0.30 - rt * 0.04 + UP * 0.05, up) + UP * lift;
                reach = [
                    Some((r, down_pole)),
                    Some((l, -f * 0.8 - UP * 0.8 - rt * 0.6)),
                ];
                if k > 0.42 && !self.did {
                    self.did = true;
                    let kg = s.f.carve(g.x, g.y + 0.015, g.z, 0.09, 0.10, 0.09, 0.0, 0.8);
                    self.kg = kg.min(0.16);
                    if kg > self.kg {
                        s.burst(
                            v3(g.x, g.y + 0.05, g.z),
                            c3(-f * 0.3 + UP * 0.9),
                            kg - self.kg,
                            0.07,
                            0.7,
                            190.0,
                            c3(UP),
                        );
                    }
                    self.armed = self.kg > 0.01;
                }
                if k >= 1.0 {
                    self.wait = 0.25 + rng.f() * 0.9 * lv.aim;
                    self.go(if self.armed { St::Hide } else { St::Scoop });
                }
            }
            St::Hide => {
                yaw = face;
                cr = 0.85;
                reach[0] = Some((chest + f * 0.30 + rt * 0.06, down_pole));
                if t > self.wait {
                    if rng.f() < 0.25 {
                        self.ci = (self.ci + 1 + (rng.f() * 2.0) as usize) % self.covers.len();
                        self.beside = Vec2::ZERO;
                        self.go(St::Move);
                    } else {
                        self.go(St::Aim);
                    }
                }
            }
            St::Aim => {
                yaw = face;
                let k = clamp(t / 0.3, 0.0, 1.0);
                let w = head
                    + rt * lerp(0.10, 0.27, k)
                    + f * lerp(0.2, -0.16, k)
                    + UP * lerp(-0.2, 0.08, k);
                reach = [
                    Some((w, rt * 0.6 - UP * 0.5 - f * 0.3)),
                    Some((
                        head + f * 0.40 - rt * 0.15 - UP * 0.16,
                        -rt * 0.7 - UP * 0.6,
                    )),
                ];
                if t > 0.3 + lv.aim {
                    self.go(St::Throw);
                }
            }
            St::Throw => {
                yaw = face;
                let k = clamp(t / 0.16, 0.0, 1.0);
                let w = head
                    + rt * lerp(0.27, 0.02, k)
                    + f * lerp(-0.16, 0.46, k)
                    + UP * lerp(0.08, -0.02, k);
                reach[0] = Some((w, rt * 0.6 - UP * 0.6));
                if t > 0.09 && !self.did && self.armed {
                    self.did = true;
                    if let Some(j) = self.tg {
                        let from = self.ball_at();
                        let m = marks[j];
                        let d = from.distance(m.chest);
                        let lead = Vec3::new(m.vel.x, 0.0, m.vel.y) * (d / lv.sp * lv.lead);
                        let to = m.chest + lead + UP * 0.05;
                        let mut v = lob(from, to, lv.sp * (0.92 + 0.16 * rng.f()));
                        let e = lv.err * (1.0 + 0.5 * m.vel.length() / 3.0);
                        let mut g = || (rng.f() + rng.f() + rng.f() - 1.5) * 1.2;
                        v = Quat::from_axis_angle(UP, g() * e) * v;
                        v.y += g() * e * lv.sp * 0.7;
                        balls.throw_by(
                            s,
                            Thrown {
                                p: from,
                                q: Quat::IDENTITY,
                                speed: v.length(),
                                r: 0.05,
                                kg: self.kg,
                                pack: 0.55,
                                mesh: ball.clone(),
                            },
                            v,
                            me as u8,
                        );
                        out.push(Event::Throw(0.4 / (1.0 + eye.distance(from) * 0.2)));
                        (self.armed, self.kg) = (false, 0.0);
                    }
                }
                if t > 0.45 {
                    if rng.f() < 0.3 {
                        self.ci = (self.ci + 1 + (rng.f() * 2.0) as usize) % self.covers.len();
                        self.beside = Vec2::ZERO;
                        self.go(St::Move);
                    } else {
                        self.go(St::Scoop);
                    }
                }
            }
            St::Down => {
                let k = smooth(0.0, 0.5, t) * (1.0 - smooth(3.6, 4.4, t));
                cr = k * 1.25;
                lean = -0.75 * k;
                let g = Vec3::new(b.pos.x, 0.0, b.pos.y);
                for (h, sd) in [(0, 1.0), (1, -1.0)] {
                    let mut p = g + rt * (sd * 0.42) - f * 0.25;
                    p.y = s.f.surf(p.x, p.z) + 0.05;
                    if k > 0.3 {
                        reach[h] = Some((p, -f - UP * 0.3 + rt * sd));
                    }
                }
                if t > 4.6 {
                    let next = self.ci + 1;
                    self.spawn(s, next, rng);
                }
            }
        }
        if self.stag > 0.0 {
            vel *= 0.3;
            lean = -0.25;
        }
        self.body.reach = reach;
        let ease = |r: f32| 1.0 - (-dt * r).exp();
        self.crouch += (cr - self.crouch) * ease(10.0);
        self.lean += (lean - self.lean) * ease(9.0);
        self.push *= (-dt * 5.0).exp();
        let to = self.body.pos + (vel + Vec2::new(self.push.x, self.push.z)) * dt;
        (to, yaw)
    }
    /// [`Self::think`] and [`Self::settle`] for a rival with a body of their own: they are told
    /// what to do, and take the time that it takes.
    #[allow(clippy::too_many_arguments)]
    fn play(
        &mut self,
        s: &mut Snow,
        balls: &mut Balls,
        ball: &Mesh,
        me: usize,
        marks: &[Mark],
        lv: &Skill,
        rng: &mut Rng,
        eye: Vec3,
        dt: f32,
        push: Push,
        out: &mut Vec<Event>,
    ) {
        let Some(mut a) = self.actor.take() else {
            return;
        };
        self.t += dt;
        let t = self.t;
        let throws = self.st == St::Throw;
        if !throws && (self.tg.is_none_or(|j| !marks[j].alive) || rng.f() < dt * 0.15) {
            self.tg = self.target(me, marks, rng);
        }
        let at = self.body.pos;
        let to = self.tg.map_or(Mark { pos: Vec2::ZERO, vel: Vec2::ZERO, chest: Vec3::Y, alive: true }, |j| marks[j]);
        self.aim = self.tg.map(|j| marks[j].pos);
        let first = !std::mem::replace(&mut self.did, true);
        let mut wish = Wish {
            face: Some((to.pos.x - at.x).atan2(to.pos.y - at.y)),
            look: Some(to.chest),
            effort: 8.0,
            ..Wish::default()
        };
        let mut vel = Vec2::ZERO;
        // where the ball should go: ahead of who runs, and a little off
        let aim = to.chest
            + Vec3::new(to.vel.x, 0.0, to.vel.y) * (at.distance(to.pos) / 10.0 * lv.lead)
            + self.miss;
        match self.st {
            St::Move => {
                let c = self.covers[self.ci];
                let d = Vec2::new(c.0, c.1) + self.beside - at;
                if d.length() < 0.3 {
                    self.go(if self.armed { St::Hide } else { St::Scoop });
                } else {
                    let (on, far) = self.onward(s, push, at + d);
                    // who faces another way turns first: setting off at once takes a wide bend
                    let ahead = on.dot(Vec2::new(self.body.yaw.sin(), self.body.yaw.cos()));
                    vel = on * (2.2 * far).min(2.6) * smooth(0.2, 0.8, ahead);
                    (wish.face, wish.look) = ((ahead < 0.8).then(|| on.x.atan2(on.y)), None);
                    if t > 16.0 {
                        self.ci = (self.ci + 1) % self.covers.len();
                        self.beside = Vec2::ZERO;
                        self.go(St::Move);
                    }
                }
            }
            St::Scoop => {
                if first && !self.armed {
                    // Not in the hole of the last scoops: a step aside the snow is whole.
                    let here = uneven(s, at);
                    let c = Vec2::from(self.covers[self.ci]);
                    let better = (0..24)
                        .map(|k| c + Vec2::from_angle(k as f32 * TAU / 12.0) * if k < 12 { 0.5 } else { 0.9 })
                        .filter(|p| p.distance(at) > 0.35 && push(s, *p, 0.5) == Vec2::ZERO)
                        .map(|p| (uneven(s, p) + 0.02 * p.distance(at), p))
                        .min_by(|a, b| a.0.total_cmp(&b.0));
                    if let Some((_, p)) = better.filter(|b| here > 0.12 && b.0 < 0.6 * here) {
                        self.beside = p - c;
                        self.go(St::Move);
                    } else {
                        a.me.order(Order::Scoop);
                    }
                }
                if a.me.armed() && a.me.free() && self.kg > 0.0 {
                    self.armed = true;
                    self.wait = 0.9 + rng.f() * 2.2 * lv.aim;
                    self.go(St::Hide);
                } else if t > 8.0 {
                    self.go(St::Scoop);
                }
            }
            St::Hide => {
                if first {
                    a.me.order(Order::Hide);
                }
                if t > self.wait {
                    a.me.order(Order::Rise);
                    let moves = rng.f() < 0.25;
                    if moves {
                        self.ci = (self.ci + 1 + (rng.f() * 2.0) as usize) % self.covers.len();
                        self.beside = Vec2::ZERO;
                    }
                    self.go(if moves { St::Move } else { St::Aim });
                }
            }
            St::Aim => {
                if a.me.free() && t > lv.aim {
                    let mut g = || (rng.f() + rng.f() + rng.f() - 1.5) * 1.2;
                    let far = at.distance(to.pos) * lv.err * (1.0 + 0.5 * to.vel.length() / 3.0);
                    self.miss = Vec3::new(g(), 0.7 * g(), g()) * far;
                    a.me.order(Order::Throw(aim));
                    self.go(St::Throw);
                } else if !self.armed {
                    self.go(St::Scoop);
                }
            }
            St::Throw => {
                a.me.aim(aim);
                if !self.armed && a.me.free() || t > 6.0 {
                    let moves = rng.f() < 0.3;
                    if moves {
                        self.ci = (self.ci + 1 + (rng.f() * 2.0) as usize) % self.covers.len();
                        self.beside = Vec2::ZERO;
                    }
                    self.go(if moves { St::Move } else { St::Scoop });
                }
            }
            St::Down => {
                // out for a while: down behind their arms, then up and to another place
                if first {
                    a.me.order(Order::Hide);
                }
                if t > 4.6 {
                    a.me.order(Order::Rise);
                    (self.warm, self.alive) = (100.0, true);
                    self.ci = (self.ci + 1) % self.covers.len();
                    self.beside = Vec2::ZERO;
                    self.go(St::Move);
                }
            }
        }
        // whoever is at a wall all the same goes along it, never into it
        let off = push(s, at + vel * dt, 0.26) / dt.max(1e-4);
        if let Some(n) = off.try_normalize() {
            vel -= n * vel.dot(n).min(0.0);
        }
        vel += off.clamp_length_max(1.2);
        wish.velocity = Vec3::new(vel.x, 0.0, vel.y);
        let mut quiet = Vec::new();
        a.step(s, &wish, dt, &mut quiet);
        if let Some(p) = a.now.scooped {
            self.kg = a.take_up(s, p);
        }
        if let Some((from, v, r)) = a.now.thrown {
            balls.throw_by(
                s,
                Thrown { p: from, q: Quat::IDENTITY, speed: v.length(), r, kg: self.kg, pack: 0.55, mesh: ball.clone() },
                v,
                me as u8,
            );
            out.push(Event::Throw(0.4 / (1.0 + eye.distance(from) * 0.2)));
            (self.armed, self.kg) = (false, 0.0);
        }
        a.show_in(&mut self.body, dt);
        self.actor = Some(a);
    }
    fn settle(&mut self, s: &mut Snow, to: Vec2, yaw: f32, dt: f32) {
        let b = &mut self.body;
        (b.crouch, b.lean) = (self.crouch.min(1.0), self.lean);
        let mut quiet = Vec::new();
        b.walk(s, to, yaw, dt, &mut quiet);
        b.pose(dt);
    }
}

/// Juniper, Otis and Wren, each with the places behind the walls they hide.
const COVERS: [&[(f32, f32)]; 3] = [
    &[(9.6, 2.4), (9.7, 3.6), (10.2, 6.4), (9.4, 1.0)],
    &[(-8.1, 2.2), (-8.0, 3.4), (-5.2, 6.0), (-8.2, 0.9)],
    &[(3.0, -6.4), (4.2, -6.2), (1.8, -6.5), (6.4, -3.4)],
];

#[derive(Debug)]
pub struct Fight {
    pub on: bool,
    /// the rivals fight each other only (the showcase)
    pub demo: bool,
    pub level: Level,
    /// knock-downs that win
    pub goal: u32,
    pub rivals: Vec<Fighter>,
    /// the walker's warmth (100 full, 0 down), score, and seconds left lying in the snow
    pub warm: f32,
    pub score: u32,
    pub down: f32,
    /// who won: 0 the walker, 1 and on a rival
    pub over: Option<u8>,
    /// the last knock-downs, newest first: who threw, who went down
    pub feed: Vec<(&'static str, &'static str)>,
    rng: Rng,
    /// the ball a rival holds and throws
    pub ball: Mesh,
}
impl Fight {
    pub fn new() -> Fight {
        let mut ball = Mesh::default();
        super::shapes::ball(&mut ball, Vec3::ZERO, 0.05, 7, 0.0);
        for v in ball.v.chunks_exact_mut(8) {
            v[7] = 0.0;
        }
        let rivals = [
            (
                "Juniper",
                Vec3::new(0.10, 0.24, 0.11),
                Vec3::new(0.72, 0.42, 0.04),
            ),
            (
                "Otis",
                Vec3::new(0.42, 0.20, 0.03),
                Vec3::new(0.05, 0.10, 0.30),
            ),
            (
                "Wren",
                Vec3::new(0.27, 0.08, 0.26),
                Vec3::new(0.62, 0.62, 0.60),
            ),
        ]
        .into_iter()
        .zip(COVERS)
        .map(|((n, c, k), cv)| Fighter::new(n, c, k, cv))
        .collect();
        Fight {
            on: false,
            demo: false,
            level: Level::Normal,
            goal: 8,
            rivals,
            warm: 100.0,
            score: 0,
            down: 0.0,
            over: None,
            feed: vec![],
            rng: Rng(4242),
            ball,
        }
    }
    pub fn start(&mut self, s: &mut Snow, level: Level) {
        self.level = level;
        for (i, f) in self.rivals.iter_mut().enumerate() {
            f.drop_ball(s);
            f.score = 0;
            f.spawn(s, i, &mut self.rng);
            if f.actor.is_none() {
                f.body.pose(1.0 / 60.0);
            }
        }
        (self.on, self.warm, self.score, self.down) = (true, 100.0, 0, 0.0);
        (self.over, self.feed) = (None, vec![]);
    }
    pub fn stop(&mut self, s: &mut Snow) {
        for f in &mut self.rivals {
            f.drop_ball(s);
        }
        self.on = false;
    }
    /// Snow held in rivals' hands, for the ledger.
    pub fn held(&self) -> f64 {
        self.rivals.iter().map(|f| f.kg as f64).sum()
    }
    fn name(&self, who: usize) -> &'static str {
        if who == 0 {
            "You"
        } else {
            self.rivals[who - 1].name
        }
    }
    /// Move the rivals. `walker` is the player's own mark; `push` keeps feet out of walls.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        s: &mut Snow,
        balls: &mut Balls,
        walker: Mark,
        eye: Vec3,
        dt: f32,
        push: Push,
        out: &mut Vec<Event>,
    ) {
        if !self.on {
            return;
        }
        let dt = if self.over.is_some() { dt * 0.35 } else { dt };
        self.down = (self.down - dt).max(0.0);
        if self.down == 0.0 && self.warm <= 0.0 {
            self.warm = 100.0;
        }
        let mut marks = vec![walker];
        marks.extend(self.rivals.iter().map(|f| Mark::of(&f.body, f.alive)));
        let lv = self.level.skill();
        for i in 0..self.rivals.len() {
            let f = &mut self.rivals[i];
            if f.actor.is_some() {
                f.play(s, balls, &self.ball, i + 1, &marks, &lv, &mut self.rng, eye, dt, push, out);
                marks[i + 1] = Mark::of(&f.body, f.alive);
                continue;
            }
            let (to, yaw) = f.think(
                s,
                balls,
                &self.ball,
                i + 1,
                &marks,
                &lv,
                &mut self.rng,
                eye,
                dt,
                push,
                out,
            );
            let to = to + push(s, to, 0.26);
            f.settle(s, to, yaw, dt);
            marks[i + 1] = Mark::of(&f.body, f.alive);
        }
        balls.people.truncate(1);
        balls
            .people
            .extend(self.rivals.iter().map(|f| targets(&f.body)));
    }
    /// A ball hit someone (0 the walker): warm them less, push them, and count a knock-down.
    #[allow(clippy::too_many_arguments)]
    pub fn struck(
        &mut self,
        s: &mut Snow,
        who: usize,
        by: u8,
        part: u8,
        v: Vec3,
        r: f32,
        pack: f32,
        out: &mut Vec<Event>,
    ) -> f32 {
        if !self.on {
            return 0.0;
        }
        let pw = clamp(v.length() / 17.0, 0.35, 1.5)
            * (r / 0.046).powf(1.4)
            * match part {
                0 => 1.7,
                3 | 4 => 0.7,
                _ => 1.0,
            }
            * (1.0 + 0.5 * pack);
        let dmg = 24.0 * pw;
        let fell = if who == 0 {
            if self.down > 0.0 {
                return 0.0;
            }
            self.warm -= dmg * self.level.skill().hurt;
            let fell = self.warm <= 0.0;
            if fell {
                self.down = 3.0;
            }
            fell
        } else {
            let f = &mut self.rivals[who - 1];
            if !f.alive {
                return 0.0;
            }
            f.warm -= dmg;
            f.push += v * (0.055 * pw);
            f.stag = 0.35;
            if let Some(a) = &mut f.actor {
                let at = targets(&f.body)[usize::from(part).min(4)].0;
                a.me.struck(v, at);
            }
            if f.actor.is_none() && f.st == St::Aim && self.rng.f() < 0.6 {
                f.drop_ball(s);
                f.go(St::Scoop);
            }
            let fell = f.warm <= 0.0;
            if fell {
                f.alive = false;
                f.drop_ball(s);
                f.go(St::Down);
                f.body.reach = [None, None];
            }
            fell
        };
        if fell {
            out.push(Event::Down { who, by });
            if by as usize != who {
                if by == 0 {
                    self.score += 1;
                } else {
                    self.rivals[by as usize - 1].score += 1;
                }
            }
            self.feed
                .insert(0, (self.name(by as usize), self.name(who)));
            self.feed.truncate(4);
            let won = if by == 0 {
                self.score
            } else {
                self.rivals[by as usize - 1].score
            };
            if won >= self.goal && self.over.is_none() {
                self.over = Some(by);
                out.push(Event::Won { by });
            }
        }
        pw
    }
    /// The score line: yours first, then each rival's, and the goal.
    pub fn board(&self) -> String {
        let mut t = format!("You {}", self.score);
        for f in &self.rivals {
            t += &format!(" · {} {}", f.name, f.score);
        }
        t += &format!(" (first to {}, {})", self.goal, self.level.name());
        if let Some(w) = self.over {
            t += &format!(" — {} won", self.name(w as usize));
        } else if self.down > 0.0 {
            t += " — you are down";
        } else {
            t += &format!(" — warmth {:.0}", self.warm.max(0.0));
        }
        t
    }
}
impl Default for Fight {
    fn default() -> Fight {
        Fight::new()
    }
}
