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
    next: usize,
    phase: f32,
    side: f32,
}

fn wrap(a: f32) -> f32 {
    (a + PI).rem_euclid(TAU) - PI
}

impl Pilot {
    #[must_use]
    pub fn new(line: Vec<Vec3>, fast: f32, beat: f32) -> Self {
        Self { line, fast, beat, swing: 0.55, shun: vec![], next: 0, phase: 0.0, side: 1.0 }
    }

    #[must_use]
    pub fn done(&self) -> bool {
        self.next + 1 >= self.line.len()
    }

    /// What they want now.
    pub fn step(&mut self, dt: f32, s: &Skier) -> Wish {
        let at = Vec2::new(s.at.x, s.at.z);
        let flat = Vec2::new(s.velocity.x, s.velocity.z);
        let speed = flat.length();
        let ahead = 4.0 + 0.9 * speed;
        while self.next + 1 < self.line.len() && Vec2::new(self.line[self.next].x, self.line[self.next].z).distance(at) < ahead {
            self.next += 1;
        }
        let Some(goal) = self.line.get(self.next) else { return Wish { brake: 1.0, ..Wish::default() } };
        let to = Vec2::new(goal.x, goal.z) - at;
        let mut home = to.x.atan2(to.y);
        let way = if speed > 0.5 { flat.x.atan2(flat.y) } else { s.yaw };
        // How far they could go one way before they hit something, up to where they look.
        let look = 1.2 * speed + 1.5;
        let clear = |to: f32| {
            let dir = Vec2::new(to.sin(), to.cos());
            self.shun
                .iter()
                .filter_map(|t| {
                    let q = Vec2::new(t.x, t.y) - at;
                    let (far, off) = (q.dot(dir), q.perp_dot(dir));
                    (far > 0.0 && off.abs() < t.z).then_some(far)
                })
                .fold(look, f32::min)
        };
        // Something in the way: of all the ways past it, the one nearest to their line.
        let mut hurry = false;
        if clear(way) < look {
            let cost = |to: f32| 4.0 * (1.0 - clear(to) / look) + wrap(to - home).abs() + 0.5 * wrap(to - way).abs();
            let best = (-16..=16)
                .map(|i| way + 0.075 * i as f32)
                .min_by(|a, b| cost(*a).total_cmp(&cost(*b)));
            home = best.unwrap_or(home);
            hurry = true;
        }
        // Too fast: further across the hill, too slow: straight down.
        let over = (speed / self.fast - 1.0).clamp(-0.8, 0.8);
        let swing = (self.swing * (1.0 + 0.9 * over)).clamp(0.10, 1.15);
        self.phase += dt;
        let off = wrap(way - home);
        // A turn is over when they have swung far enough, or when it has lasted long enough; never before
        // it has brought them round to its own side of the way down.
        let far = off * self.side;
        if (far > swing && self.phase > 0.28 * self.beat) || (far > 0.08 && self.phase > 0.5 * self.beat) {
            self.side = -self.side;
            self.phase = 0.0;
        }
        if hurry {
            let turn = (2.6 * wrap(home - way)).clamp(-1.0, 1.0);
            self.side = if turn == 0.0 { self.side } else { turn.signum() };
            return Wish { turn, brake: (speed / self.fast - 1.15).clamp(0.0, 0.6), ..Wish::default() };
        }
        let ease = (self.phase / (0.22 * self.beat)).min(1.0);
        let pull = (0.9 * (self.side * swing - off) * self.side).clamp(0.15, 1.0);
        // Late in a turn is where speed is lost.
        let brake = if far > 0.35 * swing { (2.0 * (speed / self.fast - 1.1)).clamp(0.0, 0.8) } else { 0.0 };
        Wish { turn: self.side * ease * (0.35 + 0.65 * pull), brake, ..Wish::default() }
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
        while !pilot.done() && t < 60.0 {
            let w = pilot.step(1.0 / 60.0, &s);
            s.step(1.0 / 60.0, &w, &m, &mut cover);
            t += 1.0 / 60.0;
            for q in &pilot.shun {
                close = close.min(Vec2::new(q.x, q.y).distance(Vec2::new(s.at.x, s.at.z)));
            }
            off = off.max(line.iter().map(|p| p.with_y(0.0).distance(s.at.with_y(0.0))).fold(f32::INFINITY, f32::min));
            if w.turn.abs() > 0.3 && w.turn.signum() != side {
                side = w.turn.signum();
                turns += 1;
            }
        }
        println!("{t:.1} s for 130 m, {turns} turns, nearest trunk {close:.2} m, off the line {off:.1} m, at the end {:.1} m/s", s.speed());
        assert!(pilot.done(), "stuck at {:?} after {t} s", s.at);
        assert!(close > 0.45, "into a tree: {close}");
        assert!(off < 6.0 && turns >= 8, "{off} {turns}");
    }
}
