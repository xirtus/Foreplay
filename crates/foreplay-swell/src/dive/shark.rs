// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Sharks with minds of Eris.
//!
//! Each one weighs what it knows (how hungry it is, blood in the water, how
//! near somebody is and whether they look back at it, how much it hurts, how
//! many others are at it already) and does what is worth most: it patrols,
//! follows a scent, circles, nudges to find out, rushes, eats, or leaves. A
//! rush can be read before it comes, and it can be met: with a spear, with a
//! hard stare while it still circles, or with a push at the last moment.

use super::garden::luck;
use super::life::{Animal, Mover, Who, ahead_of, stared};
use super::site::Site;
use crate::wave::ease;
use bevy_math::Vec3;
use foreplay_eris::brain::{Brain, Choice, Curve, End, FactId, Mind, Task, TaskId, Tiring};
use std::f32::consts::TAU;
use std::sync::Arc;

/// Blood in the water, spreading and drifting.
#[derive(Clone, Copy, Debug)]
pub struct Scent {
    pub at: Vec3,
    pub much: f32,
    pub age: f32,
}

impl Scent {
    /// How far away a shark finds it.
    fn reach(&self) -> f32 {
        (12.0 + 1.6 * self.age).min(75.0) * self.much.sqrt().min(1.4)
    }
}

/// What a shark can know, and what it can do.
#[derive(Clone, Debug)]
struct Sense {
    hunger: FactId,
    blood: FactId,
    near: FactId,
    met: FactId,
    seen: FactId,
    hurt: FactId,
    crowd: FactId,
    knows: FactId,
    bleeds: FactId,
    food: FactId,
    mobbed: FactId,
}

#[derive(Clone, Debug)]
struct Can {
    patrol: TaskId,
    follow: TaskId,
    circle: TaskId,
    bump: TaskId,
    rush: TaskId,
    eat: TaskId,
    flee: TaskId,
}

/// The mind all of them share. Each has its own brain.
#[derive(Clone, Debug)]
pub struct SharkMind {
    mind: Arc<Mind>,
    s: Sense,
    c: Can,
}

impl Default for SharkMind {
    fn default() -> Self {
        Self::new()
    }
}

impl SharkMind {
    #[must_use]
    pub fn new() -> Self {
        let mut m = Mind::new("shark");
        let s = Sense {
            hunger: m.fact("hunger"),
            blood: m.fact("blood"),
            // 1 is face to face, 0 is out of sight
            near: m.scaled("near", 26.0, 1.5),
            met: m.fact("met"),
            seen: m.fact("stared at"),
            hurt: m.fact("hurt"),
            crowd: m.scaled("others at it", 0.0, 2.0),
            knows: m.fact("knows what it is"),
            bleeds: m.fact("diver bleeds"),
            food: m.fact("food"),
            mobbed: m.scaled("dolphins", 14.0, 4.0),
        };
        let less = Curve::LESS;
        let calm = Curve::Rise { from: 0.05, to: 0.55 };
        let c = Can {
            patrol: m.task(Task::new("patrol").base(0.16)),
            follow: m.task(Task::new("follow the scent").pull(0.75, s.blood, Curve::Power(0.6)).gate(s.hurt, less.clone()).gate(s.mobbed, less.clone()).holds(0.08)),
            circle: m.task(
                Task::new("circle")
                    .pull(0.40, s.near, calm.clone())
                    .pull(0.25, s.hunger, Curve::LINE)
                    .pull(0.25, s.bleeds, Curve::LINE)
                    .gate(s.met, Curve::Step { at: 0.5, low: 0.0, high: 1.0 })
                    .gate(s.hurt, less.clone())
                    .gate(s.mobbed, less.clone())
                    .tiring(0.25, 0, 45.0)
                    .holds(0.06),
            ),
            bump: m.task(
                Task::new("nudge")
                    .pull(0.60, s.near, Curve::Rise { from: 0.45, to: 0.85 })
                    .pull(0.35, s.hunger, Curve::LINE)
                    .gate(s.knows, Curve::Line { at0: 0.25, at1: 1.0 })
                    .gate(s.seen, Curve::Line { at0: 1.0, at1: 0.35 })
                    .gate(s.crowd, less.clone())
                    .gate(s.hurt, less.clone())
                    .gate(s.mobbed, less.clone())
                    .step("in", Some(5.0))
                    .step("off", Some(3.0))
                    .setback(9.0)
                    .tiring(0.3, 3, 25.0)
                    .to_the_end(),
            ),
            rush: m.task(
                Task::new("rush")
                    .pull(0.55, s.bleeds, Curve::LINE)
                    .pull(0.55, s.hunger, Curve::Press { middle: 0.62, steep: 11.0 })
                    .pull(0.25, s.blood, Curve::LINE)
                    .gate(s.met, Curve::Step { at: 0.5, low: 0.0, high: 1.0 })
                    .gate(s.near, Curve::Rise { from: 0.25, to: 0.6 })
                    .gate(s.knows, Curve::Rise { from: 0.35, to: 0.8 })
                    // eye to eye it thinks twice
                    .gate(s.seen, Curve::Line { at0: 1.0, at1: 0.30 })
                    .gate(s.crowd, less.clone())
                    .gate(s.hurt, Curve::Line { at0: 1.0, at1: 0.0 })
                    .gate(s.mobbed, less.clone())
                    .step("line up", Some(1.3))
                    .step("rush", Some(4.5))
                    .step("off", Some(4.0))
                    .setback(12.0)
                    .tiring(0.22, 3, 30.0)
                    .to_the_end(),
            ),
            eat: m.task(Task::new("eat").pull(0.95, s.food, Curve::Power(0.5)).pull(0.35, s.hunger, Curve::LINE).gate(s.food, Curve::Rise { from: 0.0, to: 0.1 }).gate(s.hurt, less).holds(0.1)),
            flee: m.task(Task { tiring: Some(Tiring { each: 0.0, most: 0, recovers: 1.0 }), ..Task::new("flee").pull(1.4, s.hurt, Curve::Rise { from: 0.25, to: 0.75 }).pull(1.2, s.mobbed, Curve::Rise { from: 0.2, to: 0.8 }).holds(0.3) }),
        };
        debug_assert!(m.faults().is_empty(), "{:?}", m.faults());
        Self { mind: Arc::new(m), s, c }
    }
}

/// What is going on round the sharks.
#[derive(Clone, Copy, Debug)]
pub struct Prey {
    pub at: Vec3,
    pub vel: Vec3,
    pub eye: Vec3,
    pub aim: Vec3,
    /// 0 to 1.
    pub bleeds: f32,
    pub alive: bool,
}

/// What a shark did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    /// It comes: time to turn round.
    Rushes(usize),
    Bites(usize, Vec3),
    Nudges(usize, Vec3),
    /// It ate animal number so and so.
    Eats(usize, usize),
}

#[derive(Clone, Debug)]
pub struct Shark {
    pub body: Animal,
    pub brain: Brain,
    hunger: f32,
    /// Pain, which wears off, unlike the wound.
    pub hurt: f32,
    knows: f32,
    own: f32,
    side: f32,
    place: Vec3,
    think: f32,
    /// Where it stood when it lined up.
    bite: bool,
    /// A line in its flesh pulls it this way.
    pub tow: Vec3,
    /// Where it goes about, and how far from there.
    home: Vec3,
}

/// All sharks of the place.
#[derive(Clone, Debug)]
pub struct Sharks {
    pub mind: SharkMind,
    pub all: Vec<Shark>,
    pub scents: Vec<Scent>,
}

impl Sharks {
    /// Each body is an animal of the zoo, already in its place.
    #[must_use]
    pub fn new(bodies: Vec<Animal>) -> Self {
        let mind = SharkMind::new();
        let all = bodies
            .into_iter()
            .enumerate()
            .map(|(k, body)| Shark {
                brain: Brain::new(mind.mind.clone(), k as u32 * 77 + 5),
                hunger: 0.25 + 0.3 * luck(k, 201),
                hurt: 0.0,
                knows: 0.0,
                own: luck(k, 202),
                side: if k % 2 == 0 { 1.0 } else { -1.0 },
                place: body.at(),
                think: 0.1 * k as f32,
                bite: false,
                tow: Vec3::ZERO,
                home: body.at(),
                body,
            })
            .collect();
        Self { mind, all, scents: Vec::new() }
    }

    pub fn bleed(&mut self, at: Vec3, much: f32) {
        if let Some(s) = self.scents.iter_mut().find(|s| s.at.distance(at) < 2.5 && s.age < 6.0) {
            s.much = (s.much + much).min(3.0);
        } else if self.scents.len() < 40 {
            self.scents.push(Scent { at, much, age: 0.0 });
        }
    }

    /// What it does, in words.
    #[must_use]
    pub fn doing(&self, k: usize) -> &str {
        let b = &self.all[k].brain;
        b.doing().map_or("nothing", |d| &b.mind().tasks[d.task.0 as usize].name)
    }

    /// Why: every task it weighs, what it is worth to it now, and its two strongest reasons.
    #[must_use]
    pub fn why(&self, k: usize, now: f64) -> Vec<(String, f32, String)> {
        let b = &self.all[k].brain;
        let mut out: Vec<_> = (0..b.mind().tasks.len())
            .map(|t| {
                let id = TaskId(t as u16);
                let mut r = b.explain(id, &[]);
                r.sort_by(|a, b| b.gives.total_cmp(&a.gives));
                let words: Vec<String> = r.iter().filter(|r| !r.gate).take(2).map(|r| format!("{} {:.2}", r.fact, r.value)).collect();
                (b.mind().tasks[t].name.clone(), b.score(id, &[], now), words.join(", "))
            })
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    fn at_it(&self, k: usize) -> usize {
        let c = &self.mind.c;
        self.all.iter().enumerate().filter(|(j, s)| *j != k && s.brain.doing().is_some_and(|d| d.task == c.rush || d.task == c.bump)).count()
    }

    /// One that hunts the diver right now.
    #[must_use]
    pub fn danger(&self) -> Option<Vec3> {
        self.all.iter().find(|s| s.brain.doing().is_some_and(|d| d.task == self.mind.c.rush || d.task == self.mind.c.eat)).map(|s| s.body.at())
    }

    /// The diver pushes one off at the last moment, or a spear goes in: it wants to be elsewhere.
    pub fn sting(&mut self, k: usize, pain: f32, now: f64) {
        let s = &mut self.all[k];
        s.hurt = (s.hurt + pain).min(1.0);
        if s.hurt > 0.45 && s.brain.doing().is_some_and(|d| d.task != self.mind.c.flee) {
            s.brain.end(End::Failed, now);
            s.think = 0.0;
        }
    }

    /// `length`: how long one of a kind is, at size 1. `food`: small animals nearby that bleed or are dead, by number and place. `dolphins`: the nearest one.
    pub fn step(&mut self, site: &Site, time: f32, dt: f32, prey: &Prey, food: &[(usize, Vec3)], dolphins: &[Vec3], length: impl Fn(Who) -> f32, mut act: impl FnMut(Act)) {
        let now = f64::from(time);
        for s in &mut self.scents {
            s.age += dt;
            s.much *= (-dt * 0.030).exp();
            s.at += site.water(s.at, time) * dt;
        }
        self.scents.retain(|s| s.much > 0.03);
        let (sense, can) = (self.mind.s.clone(), self.mind.c.clone());
        for k in 0..self.all.len() {
            let others = self.at_it(k);
            let friends: Vec<Vec3> = self.all.iter().enumerate().filter(|(j, _)| *j != k).map(|(_, s)| s.body.at()).collect();
            let scents = &self.scents;
            let s = &mut self.all[k];
            let p = s.body.at();
            let (who, long) = (s.body.who, length(s.body.who));
            if s.body.health <= 0.0 {
                let down = if site.room(p).0 > 0.35 { -0.35 } else { 0.0 };
                s.body.mover.put(p + (site.water(p, time) * 0.4 + Vec3::Y * down) * dt);
                continue;
            }
            s.hunger = (s.hunger + dt * 0.0022).min(1.0);
            s.hurt = (s.hurt - dt * 0.035).max(0.0);
            let far = prey.at.distance(p);
            let meets = prey.alive && far < 24.0 && (far < 9.0 || site.hit(p, (prey.at - p) / far.max(1e-3), far - 0.8).is_none());
            s.knows = if meets { s.knows + dt * 0.035 * (1.0 + 2.0 * prey.bleeds) } else { s.knows - dt * 0.01 }.clamp(0.0, 1.0);
            let (nose, blood) = scents.iter().map(|c| (c, c.at.distance(p), c.reach())).filter(|c| c.1 < c.2).map(|(c, d, r)| (c.at, c.much.min(1.0) * (1.0 - d / r))).fold((p, 0.0f32), |a, b| if b.1 > a.1 { b } else { a });
            let meal = food.iter().map(|f| (*f, f.1.distance(p))).filter(|f| f.1 < 16.0).min_by(|a, b| a.1.total_cmp(&b.1));
            let mob = dolphins.iter().map(|d| d.distance(p)).fold(99.0, f32::min);

            // ---- think
            s.think -= dt;
            if s.think <= 0.0 {
                s.think = 0.22;
                let b = &mut s.brain;
                for (f, v) in [
                    (sense.hunger, s.hunger),
                    (sense.blood, blood),
                    (sense.near, if meets { far } else { 99.0 }),
                    (sense.met, f32::from(u8::from(meets))),
                    (sense.seen, if far < 14.0 { stared(prey.eye, prey.aim, p) } else { 0.0 }),
                    (sense.hurt, s.hurt.max(1.0 - s.body.health / 100.0 - 0.15)),
                    (sense.crowd, others as f32),
                    (sense.knows, s.knows),
                    (sense.bleeds, prey.bleeds),
                    (sense.food, meal.map_or(0.0, |m| 1.0 - m.1 / 16.0)),
                    (sense.mobbed, mob),
                ] {
                    b.set(f, v);
                }
                let mut look = b.look(now);
                for t in [can.patrol, can.follow, can.circle, can.bump, can.rush, can.eat, can.flee] {
                    // a grey reef shark comes for speared fish, and bites a person only in a frenzy; a hammerhead has a look
                    let does = match who {
                        Who::Hammerhead => t != can.bump && t != can.rush && t != can.eat && t != can.follow,
                        Who::ReefShark => t != can.bump && t != can.rush || blood > 0.35 && prey.bleeds > 0.3,
                        _ => true,
                    };
                    if does {
                        look.offer(t, 0, &[]);
                    }
                }
                if let Choice::Start(d) = look.choose() {
                    s.bite = false;
                    if d.task == can.rush {
                        act(Act::Rushes(k));
                    }
                    if d.task == can.patrol || d.task == can.flee {
                        s.place = p;
                    }
                }
            }

            // ---- do
            let doing = s.brain.doing().copied();
            let task = doing.map_or(can.patrol, |d| d.task);
            let step = doing.map_or(0, |d| d.step);
            let (way, _) = s.body.mover.way();
            let jaws = p + way * long * s.body.size * 0.43;
            // its jaw opens on the last metres, and shuts on what it finds
            let mut bite = 0.0;
            let mut fast = 0.9;
            let to = if task == can.rush {
                match step {
                    // back off a little, side on, then turn in: it can be seen
                    0 => { fast = 1.5; prey.at + (p - prey.at).with_y(0.0).normalize_or(Vec3::X) * 9.0 + Vec3::Y.cross(prey.at - p).normalize_or(Vec3::Z) * s.side * 4.0 }
                    1 => {
                        fast = 7.2;
                        // where they will be, not where they are
                        let lead = (far / 7.0).min(0.7);
                        if !s.bite && jaws.distance(prey.at) < 0.75 {
                            s.bite = true;
                            act(Act::Bites(k, jaws));
                            s.hunger = (s.hunger - 0.35).max(0.0);
                            s.brain.next_step(now);
                        }
                        bite = ease(3.2, 1.2, jaws.distance(prey.at));
                        prey.at + prey.vel * lead + (prey.at - p).normalize_or(way) * 1.6
                    }
                    _ => { fast = 4.0; p + way * 6.0 + Vec3::Y.cross(way) * s.side * 2.0 + Vec3::Y * 0.6 }
                }
            } else if task == can.bump {
                if step == 0 {
                    fast = 2.6;
                    if !s.bite && jaws.distance(prey.at) < 0.85 {
                        s.bite = true;
                        act(Act::Nudges(k, jaws));
                        s.knows = (s.knows + 0.3).min(1.0);
                        s.brain.next_step(now);
                    }
                    prey.at + prey.vel * 0.4 + (prey.at - p).normalize_or(way) * 1.2
                } else {
                    fast = 2.6;
                    p + way * 6.0 + Vec3::Y.cross(way) * s.side * 3.0
                }
            } else if task == can.circle {
                fast = 1.35 + 0.5 * s.hunger;
                // round and round, closer as it learns more
                let r = 9.5 - 4.5 * s.knows + 2.0 * (time * 0.21 + s.own * TAU).sin();
                let off = (p - prey.at).with_y(0.0).normalize_or(Vec3::X);
                prey.at + (off + off.cross(Vec3::Y) * s.side * 0.75).normalize() * r + Vec3::Y * (1.2 * (time * 0.27 + s.own * 9.0).sin())
            } else if task == can.follow {
                fast = 2.0;
                // it swings its nose from side to side over the trail
                nose + Vec3::Y.cross(nose - p).normalize_or(Vec3::X) * (time * 0.9 + s.own * TAU).sin() * (far * 0.12).min(2.5)
            } else if task == can.eat {
                fast = 4.5;
                if let Some(((id, at), _)) = meal {
                    bite = 0.8 * ease(2.0, 0.7, jaws.distance(at));
                    if jaws.distance(at) < 0.55 {
                        act(Act::Eats(k, id));
                        s.hunger = (s.hunger - 0.3).max(0.0);
                        s.brain.end(End::Done, now);
                    }
                    at + (at - p).normalize_or(way) * 0.8
                } else {
                    s.brain.end(End::Failed, now);
                    p + way * 4.0
                }
            } else if task == can.flee {
                fast = 5.5;
                let from = if mob < 14.0 { dolphins.iter().copied().min_by(|a, b| a.distance(p).total_cmp(&b.distance(p))).unwrap_or(prey.at) } else { prey.at };
                if far > 45.0 && mob > 25.0 {
                    s.brain.end(End::Done, now);
                }
                p + (p - from).with_y((p.y - from.y) * 0.2 - 0.6).normalize_or(Vec3::NEG_Z) * 9.0
            } else {
                // along the wall and the channels, from one place to the next
                if s.place.distance(p) < 3.5 {
                    let j = (time * 3.0) as usize + k * 131;
                    let a = luck(j, 203) * TAU;
                    let r = luck(j, 204).sqrt();
                    let q = match who {
                        // low over the sand, where the rays lie
                        Who::Hammerhead => s.home + Vec3::new(a.cos(), 0.0, a.sin()) * 34.0 * r,
                        // up and down along the edge of the wall
                        Who::ReefShark => s.home + Vec3::new(a.cos() * 26.0, 0.0, a.sin() * 9.0) * r,
                        _ => Vec3::new(75.0 * a.cos() * (0.35 + 0.65 * luck(j, 204)), -99.0, -22.0 + 62.0 * a.sin()),
                    };
                    s.place = site.over(q.with_y(-99.0), if who == Who::Hammerhead { 1.1 + 1.2 * luck(j, 205) } else { 1.6 + 4.5 * luck(j, 205) });
                    s.place.y = s.place.y.min(-1.6);
                }
                s.place
            };
            if step > 0 || task == can.rush || task == can.bump {
                // a part that lasts too long passes; the last one ends the task
                s.brain.pass_steps(now);
            }
            // apart from the others
            let apart: Vec3 = friends.iter().map(|f| p - *f).filter(|d| d.length() < 3.5).map(|d| d.normalize_or(Vec3::X) * 2.0).sum();
            let to = ahead_of(site, p, to + apart, 0.20 * long * s.body.size);
            if let Mover::Hunter(hunter) = &mut s.body.mover {
                hunter.bite = bite;
                // a great hammerhead swims on its side most of the time, held up by its tall back fin, now on the left, now on the right
                hunter.way.lean = if who == Who::Hammerhead && task == can.patrol { 0.95 * ((time * 0.045 + s.own * TAU).sin() * 6.0).clamp(-1.0, 1.0) } else { 0.0 };
                let m = &mut hunter.way;
                m.size = s.body.size;
                m.stroke.slow += (fast.min(2.2) - m.stroke.slow) * (1.0 - (-dt * 2.0).exp());
                m.stroke.fast = fast.max(3.0);
                m.stroke.rate = 0.75 + 0.22 * fast;
                m.stroke.turn = if fast > 5.0 { 1.9 } else { 1.0 + 0.25 * fast };
                hunter.step(dt, to, fast > 2.2);
                hunter.way.at += s.tow * dt;
            }
            s.tow *= (-dt * 3.0).exp();
            let mut q = s.body.at();
            for reach in [0.0, 0.40, -0.35] {
                let along = way * long * s.body.size * reach;
                let (room, out) = site.room(q + along);
                let need = 0.10 * long * s.body.size;
                if room < need {
                    q += out * (need - room).min(3.5 * dt);
                }
            }
            q.y = q.y.min(site.sea(q.x, q.z, time) - 0.35);
            s.body.mover.put(q);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dive::garden;

    fn sharks(places: &[Vec3]) -> Sharks {
        Sharks::new(places.iter().enumerate().map(|(k, p)| Animal::new(Who::Shark, Mover::Hunter(Box::new(foreplay_fauna::shark::GREAT_WHITE.swimmer(*p, 0.0, 0.0))), 0.7, k)).collect())
    }

    #[test]
    fn it_comes_for_blood_and_leaves_when_it_hurts() {
        let mut site = Site::reef().expect("the reef");
        garden::set_stones(&mut site);
        let me = Vec3::new(0.0, -3.0, 60.0);
        let calm = Prey { at: me, vel: Vec3::ZERO, eye: me, aim: Vec3::Z, bleeds: 0.0, alive: true };
        // full and with nothing in the water it does not bite for a while
        let mut pack = sharks(&[me + Vec3::new(20.0, 0.0, 8.0), me + Vec3::new(-24.0, 0.0, 0.0), me + Vec3::new(4.0, 0.0, 28.0)]);
        let (dt, mut t) = (1.0 / 60.0, 0.0f32);
        let mut bites = 0;
        while t < 25.0 {
            pack.step(&site, t, dt, &calm, &[], &[], |_| 4.6, |a| bites += u32::from(matches!(a, Act::Bites(..))));
            t += dt;
        }
        assert_eq!(bites, 0);
        // blood
        let hurt = Prey { bleeds: 1.0, ..calm };
        let (mut most, mut rushes) = (0, 0);
        while t < 100.0 && bites == 0 {
            pack.bleed(me, dt * 0.4);
            pack.step(&site, t, dt, &hurt, &[], &[], |_| 4.6, |a| match a {
                Act::Bites(..) => bites += 1,
                Act::Rushes(..) => rushes += 1,
                _ => {}
            });
            most = most.max((0..3).filter(|k| pack.doing(*k) == "rush").count());
            t += dt;
        }
        assert!(bites > 0 && rushes > 0 && most <= 2, "{bites} bites, {rushes} rushes, {most} at once");
        // pain
        for k in 0..3 {
            pack.sting(k, 0.9, f64::from(t));
        }
        let end = t + 7.0;
        while t < end {
            pack.step(&site, t, dt, &hurt, &[], &[], |_| 4.6, |_| {});
            t += dt;
        }
        for (k, s) in pack.all.iter().enumerate() {
            assert!(s.body.at().distance(me) > 11.0, "shark {k} stayed at {} m: {}", s.body.at().distance(me), pack.doing(k));
        }
        assert!(!pack.why(0, f64::from(t)).is_empty());
    }

    /// Reef sharks and hammerheads go about without a jerk, off the rocks, and leave a calm diver alone; a hammerhead
    /// swims on its side.
    #[test]
    fn the_shy_ones_swim_evenly_and_bite_nobody() {
        use foreplay_fauna::{hammerhead::GREAT_HAMMERHEAD, reef_shark::GREY_REEF};
        let mut site = Site::reef().expect("the reef");
        garden::set_stones(&mut site);
        let one = |who, plan: &'static foreplay_fauna::shark::Shark, x: f32, z: f32, k| Animal::new(who, Mover::Hunter(Box::new(plan.swimmer(site.over(Vec3::new(x, -99.0, z), 1.8), k as f32, k as f32))), 1.0, k);
        let mut pack = Sharks::new(vec![one(Who::ReefShark, &GREY_REEF, 2.0, -50.0, 0), one(Who::ReefShark, &GREY_REEF, 9.0, -53.0, 1), one(Who::Hammerhead, &GREAT_HAMMERHEAD, 16.0, -6.0, 2), one(Who::Hammerhead, &GREAT_HAMMERHEAD, -34.0, 30.0, 3)]);
        let me = site.over(Vec3::new(8.0, -9.0, -30.0), 2.0);
        let prey = Prey { at: me, vel: Vec3::ZERO, eye: me, aim: Vec3::Z, bleeds: 0.0, alive: true };
        let mut past = vec![crate::between::Jerks::default(); 4];
        let (mut worst, mut leans, mut inside) = ([0.0f32; 4], 0, 0);
        let dt = 1.0 / 60.0;
        for n in 0..60 * 90 {
            pack.step(&site, n as f32 * dt, dt, &prey, &[], &[], |w| if w == Who::Hammerhead { 3.6 } else { 1.7 }, |a| assert!(!matches!(a, Act::Bites(..) | Act::Nudges(..)), "{a:?}"));
            for (k, s) in pack.all.iter().enumerate() {
                let Mover::Hunter(h) = &s.body.mover else { continue };
                let pose = h.pose();
                let push = past[k].step(&pose, dt);
                if n > 120 {
                    worst[k] = worst[k].max(push);
                }
                inside += usize::from(site.room(s.body.at()).0 < 0.0);
                leans += usize::from(k > 1 && (pose.joints[0].0 * Vec3::Y).y < 0.75);
            }
        }
        println!("{worst:?}, {leans} on the side, {inside} inside");
        assert!(worst.iter().all(|w| *w < 60.0), "{worst:?}");
        assert!(leans > 60 * 45 && inside == 0, "{leans} {inside}");
    }

    #[test]
    fn dolphins_chase_it_off() {
        let site = Site::reef().expect("the reef");
        let me = Vec3::new(0.0, -3.0, 60.0);
        let hurt = Prey { at: me, vel: Vec3::ZERO, eye: me, aim: Vec3::Z, bleeds: 1.0, alive: true };
        let mut pack = sharks(&[me + Vec3::new(9.0, 0.0, 0.0)]);
        let mut t = 0.0;
        for _ in 0..60 * 8 {
            let d = pack.all[0].body.at() + Vec3::X * 4.0 * (me - pack.all[0].body.at()).normalize_or(Vec3::X);
            pack.step(&site, t, 1.0 / 60.0, &hurt, &[], &[d], |_| 4.6, |a| assert!(!matches!(a, Act::Bites(..))));
            t += 1.0 / 60.0;
        }
        assert_eq!(pack.doing(0), "flee");
    }
}
