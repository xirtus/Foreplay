// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Somebody who skis by themselves: linked turns down a line, in a rhythm of their own, wider when it
//! gets too fast, and round what stands in the way.

use crate::ski::{Skier, Wish};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};

#[derive(Clone, Debug)]
pub struct Pilot {
    /// Down the hill, a point every few metres.
    pub line: Vec<Vec3>,
    /// The speed they like, m/s, and seconds for a turn to the left and one to the right.
    pub fast: f32,
    pub beat: f32,
    /// How far they swing from the way down, radians.
    pub swing: f32,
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
        Self { line, fast, beat, swing: 0.55, shun: vec![], mates: vec![], next: 0, phase: 0.0, side: 1.0, way: 0.0, bends: 0.0, turn: 0.0 }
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

    /// What they want now.
    pub fn step(&mut self, dt: f32, s: &Skier) -> Wish {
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
        // Too fast: further across the hill, too slow: straight down.
        let over = (speed / self.fast - 1.0).clamp(-0.8, 0.8);
        let swing = (self.swing * (1.0 + 1.5 * over)).clamp(0.10, 1.15);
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
        let brake = if far > -0.5 * swing { (4.0 * (speed / self.fast - 1.0)).clamp(0.0, 0.8) } else { 0.0 };
        let rhythm = self.side * ease * (0.35 + 0.65 * pull);
        let bends = if speed > 1.0 { wrap(way - self.way) / dt * speed / HOLDS } else { 0.0 };
        self.way = way;
        self.bends += (bends.clamp(-1.0, 1.0) - self.bends) * (dt / 0.1).min(1.0);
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
