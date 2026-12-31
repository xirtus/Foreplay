// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Somebody who skis by themselves: linked turns down a line, in a rhythm of their own, wider when it
//! gets too fast, and round what stands in the way.

use crate::ski::{GRAVITY, Skier, Wish};
use bevy_math::{Vec2, Vec3};
use foreplay_motion::trick::{BACK_FULL, IRON_CROSS, SPIN_GRAB, Trick};
use std::f32::consts::{PI, TAU};

/// A lip to jump off, as somebody sees it who comes down to it.
#[derive(Clone, Copy, Debug)]
pub struct Jump {
    pub lip: Vec3,
    /// The way it throws them, and how steep, radians over the level.
    pub yaw: f32,
    pub up: f32,
    /// How much the landing falls for each metre, and how high the lip is over it.
    pub fall: f32,
    pub high: f32,
    pub wide: f32,
}

impl Jump {
    /// Seconds in the air for a speed at the lip, legs and all.
    #[must_use]
    pub fn air(&self, speed: f32) -> f32 {
        let (over, on) = (speed * self.up.sin() + SPRING, speed * self.up.cos());
        let rise = over + self.fall * on;
        (rise + (rise * rise + 2.0 * GRAVITY * self.high).sqrt()) / GRAVITY
    }

    /// The speed at the lip that gives so many seconds.
    #[must_use]
    pub fn speed(&self, air: f32) -> f32 {
        ((0.5 * GRAVITY * air - self.high / air - SPRING) / (self.up.sin() + self.fall * self.up.cos())).max(0.0)
    }
}

/// What a spring at the lip adds, m/s, as measured on our own [`Skier`].
const SPRING: f32 = 0.6;
/// The tricks they know, each off film, the wilder ones last, and how bold somebody has to be for it.
const TRICKS: [(&Trick, f32); 3] = [(&IRON_CROSS, 0.45), (&BACK_FULL, 0.75), (&SPIN_GRAB, 0.95)];
/// How much longer or shorter than on film a flight may be for its trick.
const FITS: [f32; 2] = [0.86, 1.22];

/// Where they are with a jump.
#[derive(Clone, Copy, Debug)]
struct Off {
    jump: usize,
    trick: Option<(&'static Trick, bool)>,
    flew: bool,
    /// Seconds since they landed.
    down: f32,
}

#[derive(Clone, Debug)]
pub struct Pilot {
    /// Lips they may take when they come by, and how bold they are: at 0 they only jump, near 1 they go for flips.
    pub jumps: Vec<Jump>,
    pub bold: f32,
    off: Option<Off>,
    took: usize,
    /// Down the hill, a point every few metres.
    pub line: Vec<Vec3>,
    /// The speed they like, m/s, and seconds for a turn to the left and one to the right.
    pub fast: f32,
    pub beat: f32,
    /// How far they swing from the way down, radians.
    pub swing: f32,
    /// On a trail between trees: how far to each side of its line there is room, metres. They keep to it then, look only
    /// as far ahead as the next bend, and are no faster than it lets them.
    pub narrow: Option<f32>,
    /// Where something hangs over such a trail, a trunk or a bough, that they have to duck under.
    pub low: Vec<Vec3>,
    /// Trunks and rocks: x, z, and how wide a berth.
    pub shun: Vec<Vec3>,
    /// Everybody else on the hill, where they are and how fast; tell them before each step. As on any real
    /// slope whoever is below goes first, and who comes from above gives room.
    pub mates: Vec<(Vec3, Vec3)>,
    next: usize,
    phase: f32,
    side: f32,
    /// The way they went a moment ago, how hard they turn, as a share of what skis hold, and what they last wished.
    way: f32,
    bends: f32,
    turn: f32,
}

/// The room left around somebody else, metres. A guess.
const ROOM: f32 = 2.2;
/// What skis hold sideways in soft snow, m/s2, as measured on our own [`Skier`].
const HOLDS: f32 = 8.0;

fn wrap(a: f32) -> f32 {
    (a + PI).rem_euclid(TAU) - PI
}

impl Pilot {
    #[must_use]
    pub fn new(line: Vec<Vec3>, fast: f32, beat: f32) -> Self {
        Self { jumps: vec![], bold: 0.0, off: None, took: 0, line, fast, beat, swing: 0.55, narrow: None, low: vec![], shun: vec![], mates: vec![], next: 0, phase: 0.0, side: 1.0, way: 0.0, bends: 0.0, turn: 0.0 }
    }

    #[must_use]
    pub fn done(&self) -> bool {
        self.next + 1 >= self.line.len()
    }

    /// The turn nearest to the one of their rhythm that keeps them clear for the next two seconds: they try in
    /// their head one turn and then another, along the curves that skis can really follow.
    fn free(&self, at: Vec2, way: f32, speed: f32, rhythm: f32, home: f32) -> f32 {
        const LOOK: f32 = 2.2;
        const TICK: f32 = 0.1;
        let far = LOOK * speed + 3.0;
        let still: Vec<Vec3> = self.shun.iter().filter(|q| Vec2::new(q.x, q.y).distance_squared(at) < far * far).copied().collect();
        let below = Vec2::new(home.sin(), home.cos());
        let others: Vec<(Vec2, Vec2)> = self
            .mates
            .iter()
            .map(|(p, v)| (Vec2::new(p.x, p.z), Vec2::new(v.x, v.z)))
            .filter(|(p, _)| (*p - at).dot(below) > -0.3 && p.distance(at) < far + 6.0)
            .collect();
        if speed < 0.5 || still.is_empty() && others.is_empty() {
            return rhythm;
        }
        let lane: Vec<Vec2> = self.line[self.next.saturating_sub(4)..(self.next + 12).min(self.line.len())].iter().map(|p| Vec2::new(p.x, p.z)).collect();
        let cost = |first: f32, then: f32| {
            let (mut p, mut h, mut bend, mut bad) = (at, way, self.bends, 0.0f32);
            for i in 0..(LOOK / TICK) as usize {
                let t = i as f32 * TICK;
                bend += (if t < 0.8 { first } else { then } - bend) * (TICK / 0.25);
                h += bend * HOLDS / speed.max(3.0) * TICK;
                p += Vec2::new(h.sin(), h.cos()) * speed * TICK;
                let soon = 1.0 - 0.7 * t / LOOK;
                let near = still.iter().map(|q| (q.z + 0.9 - Vec2::new(q.x, q.y).distance(p)) / 0.9);
                let met = others.iter().map(|(q, v)| (ROOM + 1.0 - (*q + *v * t).distance(p)) / 1.0);
                let close = near.chain(met).fold(0.0f32, f32::max);
                // Close is not nice, touching is out of the question.
                bad = bad.max(soon * (close.min(1.0) + 20.0 * f32::from(u8::from(close > 1.0)) * close));
            }
            2.0 * bad + (first - rhythm).powi(2) + 0.3 * (first - self.turn).powi(2) + 0.15 * wrap(h - home).powi(2) + 0.04 * (lane.iter().map(|q| q.distance(p)).fold(f32::INFINITY, f32::min) - 2.0).clamp(0.0, 15.0).powi(2)
        };
        let mut best = (f32::INFINITY, rhythm);
        for first in [rhythm, -1.0, -0.66, -0.33, 0.0, 0.33, 0.66, 1.0] {
            for then in [-1.0, -0.4, 0.4, 1.0] {
                let c = cost(first, then);
                if c < best.0 {
                    best = (c, first);
                }
            }
        }
        best.1
    }

    /// The trick for a flight: the wildest they dare that has its time there. The way round changes from one to the next.
    fn trick(&self, air: f32) -> Option<(&'static Trick, bool)> {
        TRICKS.iter().rev().find(|(t, needs)| self.bold >= *needs && (FITS[0]..FITS[1]).contains(&(air / t.lasts()))).map(|(t, _)| (*t, self.took % 2 == 1))
    }

    /// Metres from somebody to a lip, how far they are to the left of its middle, and how fast they will be there
    /// if they let it run.
    fn seen(j: &Jump, s: &Skier) -> (f32, f32, f32) {
        let on = Vec2::new(j.yaw.sin(), j.yaw.cos());
        let to = Vec2::new(j.lip.x - s.at.x, j.lip.z - s.at.z);
        // Snow and air take about a sixth of what the hill gives, as measured on our own [`Skier`].
        let run = s.speed().powi(2) + 2.0 * GRAVITY * 0.85 * (s.feet().y - j.lip.y);
        (to.dot(on), -to.dot(Vec2::new(on.y, -on.x)), run.max(0.0).sqrt())
    }

    /// What they have in mind for a lip: how long they want to fly.
    fn mind(&self) -> f32 {
        TRICKS.iter().rev().find(|(_, needs)| self.bold >= *needs).map_or(1.4, |(t, _)| t.lasts())
    }

    /// The lip they are coming to, if there is one: the way to go, how fast, and how wide they may still swing.
    fn comes(&self, s: &Skier) -> Option<(f32, f32, f32)> {
        self.jumps.iter().find_map(|j| {
            let (far, side, _) = Self::seen(j, s);
            if !(0.0..60.0).contains(&far) || side.abs() > 4.0 + 0.5 * far {
                return None;
            }
            // Too late to come straight: past it, on the side where they are.
            if far < 7.0 {
                return Some((j.yaw + 0.6 * side.signum(), self.fast, 0.3));
            }
            let lip = j.speed(self.mind());
            let fast = (lip * lip - 2.0 * GRAVITY * 0.85 * (s.feet().y - j.lip.y)).max(0.0).sqrt();
            let fast = if far < 40.0 { fast.clamp(3.5, self.fast.max(9.0)) } else { self.fast };
            Some((j.yaw - (side / (0.45 * far).max(3.0)).atan(), fast, ((far - 6.0) / 40.0).clamp(0.12, 1.0)))
        })
    }

    /// Straight at a lip, off it, and down on the other side.
    fn jump(&mut self, dt: f32, s: &Skier) -> Option<Wish> {
        let flat = Vec2::new(s.velocity.x, s.velocity.z);
        let way = if flat.length() > 0.5 { flat.x.atan2(flat.y) } else { s.yaw };
        if self.off.is_none() {
            let jump = self.jumps.iter().position(|j| {
                let (far, side, lip) = Self::seen(j, s);
                // On line, or not at all.
                let there = side + far * wrap(way - j.yaw).tan();
                (5.0..9.0 + 0.6 * s.speed()).contains(&far) && there.abs() < 0.30 * j.wide && side.abs() < 0.5 * j.wide && lip > 3.0
            })?;
            self.off = Some(Off { jump, trick: None, flew: false, down: 0.0 });
        }
        let mut off = self.off?;
        let j = self.jumps[off.jump];
        let (far, side, lip) = Self::seen(&j, s);
        let speed = s.speed();
        let wish = if s.air > 0.08 && far < 0.5 && off.down == 0.0 {
            off.flew = true;
            Wish { trick: off.trick, ..Wish::default() }
        } else if off.flew || far < -1.0 {
            // They let it run out before they turn again.
            off.down += dt;
            Wish { turn: (-1.2 * wrap(way - j.yaw)).clamp(-0.4, 0.4), ..Wish::default() }
        } else {
            let goal = -(side / (0.45 * far).max(3.0)).atan();
            let turn = (2.2 * (wrap(j.yaw - way) + goal)).clamp(-0.8, 0.8) * (far / 3.0).clamp(0.0, 1.0);
            let over = lip - j.speed(self.mind());
            if far < 0.45 * speed && off.trick.is_none() {
                off.trick = self.trick(j.air(lip));
            }
            let pop = if far < 0.12 * speed { 1.0 } else if far < 4.0 { 0.33 } else { 0.0 };
            let (brake, tuck) = if far > 4.0 { ((0.4 * over).clamp(0.0, 0.5) * (1.0 - 2.5 * turn.abs()).max(0.0), (-0.5 * over).clamp(0.0, 1.0)) } else { (0.0, 0.0) };
            Wish { turn, brake, tuck, pop, trick: off.trick, ..Wish::default() }
        };
        self.off = Some(off);
        if off.down > 0.7 {
            self.off = None;
            self.took += 1;
            (self.phase, self.side) = (0.0, if self.took % 2 == 1 { 1.0 } else { -1.0 });
            self.way = way;
        }
        Some(wish)
    }

    /// The line `far` metres on from point `i` and a share `u` of the way to the next.
    fn on(&self, (mut i, u): (usize, f32), mut far: f32) -> Vec2 {
        let at = |i: usize| Vec2::new(self.line[i.min(self.line.len() - 1)].x, self.line[i.min(self.line.len() - 1)].z);
        far += u * at(i).distance(at(i + 1));
        while i + 2 < self.line.len() && far > at(i).distance(at(i + 1)) {
            far -= at(i).distance(at(i + 1));
            i += 1;
        }
        at(i) + (at(i + 1) - at(i)).normalize_or_zero() * far
    }

    /// Along a trail with trees right beside it.
    fn follow(&mut self, dt: f32, s: &Skier, half: f32) -> Wish {
        /// Skis need so long until they do what somebody wants, seconds, and in a bend so much of what they hold is used.
        const LATE: f32 = 0.20;
        const USED: f32 = 0.55;
        let flat = Vec2::new(s.velocity.x, s.velocity.z);
        let speed = flat.length();
        let way = if speed > 0.5 { flat.x.atan2(flat.y) } else { s.yaw };
        let bends = if speed > 1.0 { wrap(way - self.way) / dt * speed / HOLDS } else { 0.0 };
        self.way = way;
        self.bends += (bends.clamp(-1.0, 1.0) - self.bends) * (dt / 0.1).min(1.0);
        // Where they will be when the skis answer.
        let then = way + self.bends * HOLDS / speed.max(3.0) * LATE;
        let at = Vec2::new(s.at.x, s.at.z) + flat * LATE;
        let near = |i: usize| {
            let (a, b) = (Vec2::new(self.line[i].x, self.line[i].z), Vec2::new(self.line[i + 1].x, self.line[i + 1].z));
            let u = ((at - a).dot(b - a) / (b - a).length_squared().max(1e-6)).clamp(0.0, 1.0);
            (a.lerp(b, u).distance(at), u)
        };
        let from = self.next.saturating_sub(3);
        let Some(i) = (from..(self.next + 8).min(self.line.len() - 1)).min_by(|a, b| near(*a).0.total_cmp(&near(*b).0)) else { return Wish { brake: 1.0, ..Wish::default() } };
        self.next = i + usize::from(i + 2 >= self.line.len());
        let here = (i, near(i).1);
        // The hardest bend within reach of the brakes, and how fast it can be skied.
        let fast = (0..8).map(|k| 1.5 * k as f32).fold(self.fast, |fast, far| {
            let (a, b, c) = (self.on(here, far), self.on(here, far + 1.5), self.on(here, far + 3.0));
            let bend = wrap((c - b).x.atan2((c - b).y) - (b - a).x.atan2((b - a).y)).abs() / 1.5;
            fast.min(((USED * HOLDS / bend.max(1e-3)) + 2.0 * 1.5 * far).sqrt())
        });
        // A little from side to side, as far as there is room.
        self.phase += dt;
        let look = (0.42 * speed).max(2.2);
        let ahead = self.on(here, look);
        let on = (self.on(here, look + 0.5) - ahead).normalize_or(Vec2::Y);
        let to = ahead + Vec2::new(on.y, -on.x) * ((self.phase * PI / self.beat).sin() * (0.5 * self.swing * half)) - at;
        let off = wrap(to.x.atan2(to.y) - then);
        let turn = (2.0 * off.sin() / to.length().max(1.0) * speed * speed / HOLDS).clamp(-1.0, 1.0);
        self.turn = turn;
        self.side = if turn < 0.0 { -1.0 } else { 1.0 };
        if speed < 1.6 {
            return Wish { turn: turn * 0.5, shove: 1.0, ..Wish::default() };
        }
        // Down in good time before what hangs low, and up again once the head is through.
        let tuck = self.low.iter().map(|p| {
            let to = Vec2::new(p.x - s.at.x, p.z - s.at.z);
            let far = if to.length() > 14.0 { f32::INFINITY } else { to.dot(flat) / (speed * speed).max(0.1) };
            if far > 0.0 { ((0.9 - far) / 0.35).clamp(0.0, 1.0) } else { ((far + 0.75 / speed + 0.12) / 0.12).clamp(0.0, 1.0) }
        }).fold(0.0, f32::max);
        // There is no way past anybody: they stay a few lengths behind.
        let fast = self.mates.iter().map(|(p, v)| (Vec2::new(p.x - s.at.x, p.z - s.at.z), Vec2::new(v.x, v.z).length())).filter(|(to, _)| to.dot(flat) > 0.0 && to.length() < 15.0).fold(fast, |f, (to, v)| f.min((v + 0.8 * (to.length() - 5.0)).max(2.0)));
        // Nobody goes fast at something that hangs in their way.
        let fast = self.low.iter().map(|p| Vec2::new(p.x - s.at.x, p.z - s.at.z)).filter(|to| to.dot(flat) > 0.0 && to.length() < 20.0).fold(fast, |f, to| f.min((25.0 + 2.0 * 1.5 * (to.length() - 4.0).max(0.0)).sqrt()));
        Wish { turn, tuck: 2.0 * tuck, brake: (2.0 * (speed / fast - 1.0)).clamp(0.0, 0.85) * (1.0 - 0.6 * tuck), ..Wish::default() }
    }

    /// What they want now.
    pub fn step(&mut self, dt: f32, s: &Skier) -> Wish {
        if let Some(w) = self.jump(dt, s) {
            self.turn = w.turn;
            return w;
        }
        if let Some(half) = self.narrow {
            return self.follow(dt, s, half);
        }
        let at = Vec2::new(s.at.x, s.at.z);
        let flat = Vec2::new(s.velocity.x, s.velocity.z);
        let speed = flat.length();
        let ahead = 4.0 + 0.9 * speed;
        let flat_at = |i: usize| Vec2::new(self.line[i].x, self.line[i].z);
        // On to the next point when this one is near, or already behind them.
        while self.next + 1 < self.line.len()
            && (flat_at(self.next).distance(at) < ahead || (flat_at(self.next + 1) - flat_at(self.next)).dot(at - flat_at(self.next)) > 0.0)
        {
            self.next += 1;
        }
        let Some(goal) = self.line.get(self.next) else { return Wish { brake: 1.0, ..Wish::default() } };
        let to = Vec2::new(goal.x, goal.z) - at;
        // The way the line goes there, and back towards it when they are off it.
        let on = (self.next + 1).min(self.line.len() - 1);
        let along = flat_at(on) - flat_at(on.saturating_sub(2));
        let along = along.x.atan2(along.y);
        let home = along + wrap(to.x.atan2(to.y) - along).clamp(-0.6, 0.6);
        let way = if speed > 0.5 { flat.x.atan2(flat.y) } else { s.yaw };
        // Before a lip they come onto its line, as fast as it asks for, in smaller and smaller turns.
        let (home, fast, wide) = self.comes(s).unwrap_or((home, self.fast, 1.0));
        // Too fast: further across the hill, too slow: straight down.
        let over = (speed / fast - 1.0).clamp(-0.8, 0.8);
        let swing = (self.swing * (1.0 + 1.5 * over)).clamp(0.10, 1.15) * wide;
        self.phase += dt;
        let off = wrap(way - home);
        // A turn is over when they have swung far enough, or when it has lasted long enough; never before
        // it has brought them round to its own side of the way down.
        let far = off * self.side;
        if (far > swing && self.phase > 0.28 * self.beat) || (far > 0.08 && self.phase > 0.5 * self.beat * (1.0 + 1.0 * over.max(0.0))) {
            self.side = -self.side;
            self.phase = 0.0;
        }
        let ease = (self.phase / (0.22 * self.beat)).min(1.0);
        let pull = (0.9 * (self.side * swing - off) * self.side).clamp(0.15, 1.0);
        // From the middle of a turn on is where speed is lost.
        let brake = if far > -0.5 * swing { (4.0 * (speed / fast - 1.0)).clamp(0.0, 0.8) } else { 0.0 };
        // A lip that comes too fast wants a check: skis across, on the line they are on.
        let checks = if wide < 0.9 && wrap(way - home).abs() < 0.45 { (1.2 * (speed / fast - 1.05)).clamp(0.0, 1.0) } else { 0.0 };
        let brake = brake.max(checks);
        let rhythm = self.side * ease * (0.35 + 0.65 * pull);
        let bends = if speed > 1.0 { wrap(way - self.way) / dt * speed / HOLDS } else { 0.0 };
        self.way = way;
        self.bends += (bends.clamp(-1.0, 1.0) - self.bends) * (dt / 0.1).min(1.0);
        // The last turns before a lip are none: they steer onto its line.
        let rhythm = if wide < 0.5 { (2.0 * wrap(home - way)).clamp(-1.0, 1.0) } else { rhythm };
        let turn = self.free(at, way, speed, rhythm, home);
        self.turn = turn;
        if turn * self.side < -0.3 {
            // Out of the rhythm for something in the way: it starts anew from there.
            (self.side, self.phase) = (turn.signum(), 0.0);
        }
        // Stuck or nearly so: straight on, with both poles.
        if speed < 1.6 {
            return Wish { turn: turn * 0.5, shove: 1.0, ..Wish::default() };
        }
        Wish { turn, brake, ..Wish::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mountain::tests::hill;
    use crate::ski::{Build, Skis};
    use foreplay_snow::cover::Cover;

    /// Down a wild hill through a forest, nobody steering but the pilot.
    #[test]
    fn finds_the_way_through_the_trees() {
        let m = hill();
        let line = m.best(130.0, 0.5);
        let trees = m.forest(&line, 5.0, Vec2::new(100.0, 100.0), 110.0, 3.4);
        let mut pilot = Pilot::new(line.clone(), 8.5, 2.6);
        pilot.shun = trees.iter().map(|t| Vec3::new(t.at.x, t.at.z, 1.1)).collect();
        let mut cover = Cover::new(0.05);
        let way = line[3] - line[0];
        let yaw = way.x.atan2(way.z);
        let mut s = Skier::new(&m, &cover, line[0].x, line[0].z, yaw).with(Build::default(), Skis::POWDER);
        s.velocity = way.normalize() * 6.0;
        let (mut close, mut off, mut turns, mut side, mut t) = (f32::INFINITY, 0.0f32, 0, 0.0f32, 0.0);
        let (mut sum, mut n, mut top) = (0.0f32, 0.0f32, 0.0f32);
        while !pilot.done() && t < 60.0 {
            let w = pilot.step(1.0 / 60.0, &s);
            s.step(1.0 / 60.0, &w, &m, &mut cover);
            t += 1.0 / 60.0;
            for q in &pilot.shun {
                close = close.min(Vec2::new(q.x, q.y).distance(Vec2::new(s.at.x, s.at.z)));
            }
            (sum, n, top) = (sum + s.speed(), n + 1.0, top.max(s.speed()));
            off = off.max(line.iter().map(|p| p.with_y(0.0).distance(s.at.with_y(0.0))).fold(f32::INFINITY, f32::min));
            if w.turn.abs() > 0.3 && w.turn.signum() != side {
                side = w.turn.signum();
                turns += 1;
            }
        }
        println!("{t:.1} s for 130 m, {turns} turns, nearest trunk {close:.2} m, off the line {off:.1} m, at the end {:.1} m/s, mean {:.1}, most {top:.1}", s.speed(), sum / n);
        assert!(pilot.done(), "stuck at {:?} after {t} s", s.at);
        assert!(close > 0.45, "into a tree: {close}");
        assert!(sum / n < 10.5 && top < 13.0, "too fast: {} {top}", sum / n);
        assert!(off < 6.0 && turns >= 8, "{off} {turns}");
    }

    /// A trail that winds down between trees, hardly wider than they are: they stay on it, and not at a walk.
    #[test]
    fn keeps_to_a_narrow_trail() {
        let mut m = hill();
        let line: Vec<Vec3> = m.best(110.0, 0.5).iter().enumerate().map(|(i, p)| *p + Vec3::X * 2.6 * (i as f32 * 0.45).sin()).collect();
        m.tread(&line, 1.1, 330.0);
        let way = (line[1] - line[0]).with_y(0.0).normalize();
        for fast in [6.0, 7.5] {
            let mut pilot = Pilot::new(line.clone(), fast, 1.7);
            pilot.narrow = Some(1.1);
            let mut cover = Cover::new(0.05);
            let mut s = Skier::new(&m, &cover, line[0].x, line[0].z, way.x.atan2(way.z)).with(Build::default(), Skis::POWDER);
            s.velocity = way * 4.0;
            let (mut off, mut sum, mut n, mut t) = (vec![], 0.0f32, 0.0f32, 0.0f32);
            while !pilot.done() && t < 60.0 {
                let w = pilot.step(1.0 / 60.0, &s);
                s.step(1.0 / 60.0, &w, &m, &mut cover);
                t += 1.0 / 60.0;
                let here = Vec2::new(s.at.x, s.at.z);
                off.push(line.windows(2).map(|w| {
                    let (a, b) = (Vec2::new(w[0].x, w[0].z), Vec2::new(w[1].x, w[1].z));
                    a.lerp(b, ((here - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0)).distance(here)
                }).fold(f32::INFINITY, f32::min));
                (sum, n) = (sum + s.speed(), n + 1.0);
            }
            off.sort_by(f32::total_cmp);
            let (most, usual) = (off[off.len() - 1], off[off.len() / 2]);
            println!("{fast}: {t:.1} s, {:.1} m/s, usually {usual:.2} m off the middle, at most {most:.2}", sum / n);
            assert!(pilot.done() && most < 1.0 && usual < 0.35 && sum / n > 4.5);
        }
    }

    /// A dead trunk lies across the trail: their head goes through under it, and comes up again behind.
    #[test]
    fn ducks_under_a_trunk() {
        use crate::rider::Rider;
        let mut m = hill();
        let line: Vec<Vec3> = m.best(110.0, 0.5).iter().enumerate().map(|(i, p)| *p + Vec3::X * 2.0 * (i as f32 * 0.4).sin()).collect();
        m.tread(&line, 1.1, 330.0);
        let way = (line[1] - line[0]).with_y(0.0).normalize();
        let trunk = line[line.len() / 2];
        let mut pilot = Pilot::new(line.clone(), 7.0, 1.7);
        (pilot.narrow, pilot.low) = (Some(1.1), vec![trunk]);
        let mut cover = Cover::new(0.05);
        let mut r = Rider::new(foreplay_motion::duo::Build::plain(1.78), Skis::POWDER, &m, &cover, (line[0].x, line[0].z), way.x.atan2(way.z));
        r.skier.velocity = way * 4.0;
        let (mut under, mut free, mut n) = (0.0f32, 0.0f32, 0.0f32);
        for _ in 0..(12 * 60) {
            let w = pilot.step(1.0 / 60.0, &r.skier);
            r.step(1.0 / 60.0, &w, &m, &mut cover);
            let head = r.limbs()[1].ends[1];
            let high = head.y + 0.10 - cover.top(&m, head.x, head.z);
            let off = (head - trunk).with_y(0.0).length();
            if off < 1.0 {
                under = under.max(high);
            } else if off > 12.0 && w.turn.abs() < 0.3 {
                (free, n) = (free + high, n + 1.0);
            }
        }
        println!("the crown is {:.2} m over the snow, under the trunk at most {under:.2}", free / n);
        assert!(under > 0.0 && under < 1.40 && free / n > 1.4 && r.tumble.is_none());
    }

    /// Fallen straight into deep snow, with the rim of their own hole all round: they tread it down, push off
    /// with both poles and ski on.
    #[test]
    fn nobody_stays_in_a_hole() {
        let m = crate::slope::Slope::new(28.0, 2.6, 70.0);
        let line: Vec<Vec3> = (0..30).map(|i| Vec3::new(0.0, 0.0, 2.0 * i as f32)).collect();
        for drop in [3.0, 9.0] {
            let mut pilot = Pilot::new(line.clone(), 8.5, 2.4);
            let mut cover = Cover::new(0.05);
            let mut s = Skier::new(&m, &cover, 0.0, 0.0, 0.0).with(Build::default(), Skis::POWDER);
            s.at.y += drop;
            s.velocity = Vec3::ZERO;
            let (mut t, mut deep) = (0.0f32, 0.0f32);
            while s.at.z < 20.0 && t < 40.0 {
                let w = pilot.step(1.0 / 60.0, &s);
                s.step(1.0 / 60.0, &w, &m, &mut cover);
                t += 1.0 / 60.0;
                deep = deep.max(s.sunk);
            }
            println!("from {drop} m up {deep:.1} m deep, and 20 m on after {t:.1} s at {:.1} m/s", s.speed());
            assert!(deep > 0.8 && t < 30.0, "{deep} {t} at {:?}", s.at);
        }
    }

    /// They come down in turns, see the lip, take it straight, and the trick has its time in the air.
    #[test]
    fn who_is_bold_flips_off_the_lip() {
        use crate::rider::Rider;
        use crate::slope::{Kicker, Slope};
        let k = Kicker::booter(1.0, 34.0);
        let slope = Slope { kicker: Some(k), ..Slope::new(28.0, 1.2, 220.0) };
        for bold in [0.0, 0.5, 0.9] {
            let mut cover = Cover::new(0.05);
            let line: Vec<Vec3> = (0..45).map(|i| Vec3::new(0.0, 0.0, 2.0 * i as f32)).collect();
            let mut pilot = Pilot::new(line, 8.0, 2.4);
            pilot.bold = bold;
            pilot.jumps = vec![k.jump(slope.fall)];
            let mut r = Rider::new(foreplay_motion::duo::Build::plain(1.78), Skis::MOGUL, &slope, &cover, (0.0, 0.0), 0.0);
            r.skier.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * 6.0;
            let (mut air, mut over, mut aside, mut turns, mut side, mut lip) = (0.0f32, false, 0.0f32, 0, 0.0f32, 0.0);
            let mut thinks = 0.0;
            for _ in 0..(11 * 60) {
                let w = pilot.step(1.0 / 60.0, &r.skier);
                r.step(1.0 / 60.0, &w, &slope, &mut cover);
                let s = &r.skier;
air = air.max(s.air);
                over |= (r.now.body.rot[0] * Vec3::Y).y < -0.7;
                if s.at.z < k.lip[1] {
                    aside = s.at.x - k.lip[0];
                    (lip, thinks) = (s.speed(), pilot.jumps[0].air(s.speed()));
                }
                if w.turn.abs() > 0.3 && w.turn.signum() != side {
                    side = w.turn.signum();
                    turns += 1;
                }
                assert!(r.tumble.is_none(), "fell");
            }
            println!("bold {bold}: {turns} turns, {lip:.1} m/s and {aside:.2} m beside the middle at the lip, {air:.2} s in the air ({thinks:.2} thought), over {over}, on at {:.1} m/s, z {:.0}", r.skier.speed(), r.skier.at.z);
            assert!(aside.abs() < 0.9 && turns >= 4, "beside the lip: {aside}, {turns}");
            assert!((air - thinks).abs() < 0.25, "{air} {thinks}");
            // Both tricks they know go over backwards.
            assert_eq!(over, bold > 0.4);
        }
    }

    /// Four on one line through the forest, the quickest last: nobody touches anybody.
    #[test]
    fn whoever_comes_from_above_gives_room() {
        let m = hill();
        let line = m.best(130.0, 0.5);
        let trees = m.forest(&line, 6.0, Vec2::new(100.0, 100.0), 110.0, 3.4);
        let shun: Vec<Vec3> = trees.iter().map(|t| Vec3::new(t.at.x, t.at.z, 1.1)).collect();
        let mut cover = Cover::new(0.05);
        let way = line[3] - line[0];
        let mut all: Vec<(Pilot, Skier)> = (0..4)
            .map(|k| {
                let from = line[2 * (3 - k)];
                let mut s = Skier::new(&m, &cover, from.x, from.z, way.x.atan2(way.z)).with(Build::default(), Skis::POWDER);
                s.velocity = way.normalize() * 6.0;
                let mut p = Pilot::new(line.clone(), 7.0 + 1.0 * k as f32, 2.6 - 0.15 * k as f32);
                p.shun = shun.clone();
                (p, s)
            })
            .collect();
        let (mut near, mut trunk, mut t) = ((f32::INFINITY, 0.0), f32::INFINITY, 0.0);
        while t < 60.0 && all.iter().any(|(p, _)| !p.done()) {
            let now: Vec<(Vec3, Vec3)> = all.iter().map(|(_, s)| (s.at, s.velocity)).collect();
            for (k, (p, s)) in all.iter_mut().enumerate().filter(|(_, (p, _))| !p.done()) {
                p.mates = now.iter().enumerate().filter(|(j, _)| *j != k).map(|(_, x)| *x).collect();
                let w = p.step(1.0 / 60.0, s);
                s.step(1.0 / 60.0, &w, &m, &mut cover);
                for q in &shun {
                    trunk = trunk.min(Vec2::new(q.x, q.y).distance(Vec2::new(s.at.x, s.at.z)));
                }
            }
            t += 1.0 / 60.0;
            for i in 0..4 {
                for j in 0..i {
                    let far = all[i].1.at.distance(all[j].1.at);
                    if !all[i].0.done() && !all[j].0.done() && far < near.0 {
                        near = (far, t);
                    }
                }
            }
        }
        println!("{t:.1} s, nearest to each other {near:.2?}, to a trunk {trunk:.2}");
        assert!(all.iter().all(|(p, _)| p.done()), "somebody is stuck");
        assert!(near.0 > 1.2 && trunk > 0.45, "{near:?} {trunk}");
    }
}
