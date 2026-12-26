// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Ski cross: four at once down one course, with a start ramp, rollers and turns that have a raised outer wall.
//! The start, the crouch, how close they go and how the walls are shaped are by eye from reference clips.

use crate::ski::{GRAVITY, Skier, Wish};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// A course down a slope towards +z.
#[derive(Clone, Copy, Debug)]
pub struct Cross {
    /// Where the turns begin and where they end, metres down.
    pub bends: [f32; 2],
    /// From one turn to the next one on the same side, and how far they swing out.
    pub long: f32,
    pub wide: f32,
    /// Half as wide as the course is.
    pub half: f32,
    /// The speed its turns are built for: at it the wall carries them.
    pub fast: f32,
    /// How high the start stands over the slope, metres.
    pub start: f32,
    /// Rollers: from, to, from top to top, how high.
    pub rollers: [f32; 4],
}

fn ease(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn wrap(a: f32) -> f32 {
    (a + PI).rem_euclid(TAU) - PI
}

impl Cross {
    /// Three rollers, then turns of about 25 m.
    pub const RUN: Self = Self { bends: [44.0, 192.0], long: 88.0, wide: 8.0, half: 5.0, fast: 13.0, start: 1.6, rollers: [11.0, 38.0, 9.0, 0.6] };

    /// Where the middle of the course is, `z` metres down.
    #[must_use]
    pub fn mid(&self, z: f32) -> f32 {
        let [from, to] = self.bends;
        let swings = ease((z - from) / (0.35 * self.long)) * ease((to - z) / (0.35 * self.long));
        self.wide * swings * (TAU * (z - from) / self.long).sin()
    }

    /// How much it bends to the left there, 1/m.
    #[must_use]
    pub fn bend(&self, z: f32) -> f32 {
        const D: f32 = 2.0;
        let (a, b, c) = (self.mid(z - D), self.mid(z), self.mid(z + D));
        let along = (c - a) / (2.0 * D);
        (a + c - 2.0 * b) / (D * D) / (1.0 + along * along).powf(1.5)
    }

    /// How far to the left of the middle somebody is, across the way.
    #[must_use]
    pub fn off(&self, x: f32, z: f32) -> f32 {
        let along = (self.mid(z + 0.5) - self.mid(z - 0.5)).atan();
        (x - self.mid(z)) * along.cos()
    }

    /// How high the snow stands over the plain slope.
    #[must_use]
    pub fn high(&self, x: f32, z: f32) -> f32 {
        // The turns, with the outer wall steeper the further out, and a bank of its own behind it.
        let bend = self.bend(z);
        let out = -self.off(x, z) * bend.signum();
        let tilt = (bend.abs() * self.fast * self.fast / GRAVITY).min(0.75) * ease(bend.abs() / 0.012);
        let u = (out + 0.6 * self.half).max(0.0);
        let rim = 1.7 * self.half;
        let wall = tilt * u.min(rim).powi(2) / (2.0 * rim) * 1.25;
        let wall = wall * (1.0 - ease((u - rim - 0.6) / 4.0));
        // The start: a floor for the gate, a drop, and out onto the slope.
        let gate = self.start * (1.0 - ease((z + 0.5) / 11.0)) * (1.0 - ease((x.abs() - self.half - 1.5) / 3.0));
        let [from, to, long, high] = self.rollers;
        let inside = ease((z - from) / long) * ease((to - z) / long);
        let rolls = high * inside * (0.5 - 0.5 * (TAU * (z - from) / long).cos()) * (1.0 - ease((x.abs() - self.half - 1.0) / 2.5));
        wall + gate + rolls
    }

    /// Down it as fast as it goes, `lane` metres to the left of the middle, and round the others. `low` is how deep they
    /// tuck, 0 to 1, and `mates` where the others are and how fast.
    #[must_use]
    pub fn ride(&self, s: &Skier, lane: f32, low: f32, mates: &[(Vec3, Vec3)]) -> Wish {
        let (at, speed) = (Vec2::new(s.at.x, s.at.z), s.speed());
        if at.y < 1.5 && speed < 3.5 {
            return Wish { shove: 1.0, turn: (-1.5 * wrap(s.yaw)).clamp(-0.4, 0.4), ..Wish::default() };
        }
        let look = at.y + 2.5 + 0.55 * speed;
        // A turn takes them out onto its wall by itself; they aim inside of where they want to be.
        let bend = self.bend(at.y + 0.3 * speed);
        let here = self.off(s.at.x, s.at.z);
        let far = here - here.clamp(2.0 - self.half, self.half - 2.0);
        let mut lane = 0.85 * lane + 0.8 * (bend / 0.03).clamp(-1.0, 1.0) - 1.5 * far;
        for (p, v) in mates {
            // Where they will be to each other in a moment, if both go on so.
            let gap = p.z - at.y;
            let soon = 0.45;
            let now = self.off(p.x, p.z) - here;
            let then = self.off(p.x + v.x * soon, p.z + v.z * soon) - self.off(s.at.x + s.velocity.x * soon, s.at.z + s.velocity.z * soon);
            let aside = if then * now < 0.0 { 0.1 * now.signum() } else if then.abs() < now.abs() { then } else { now };
            // Beside each other a metre of room, and out from behind somebody who is slower.
            if gap.abs() < 1.9 && aside.abs() < 1.6 {
                lane -= aside.signum() * (1.6 - aside.abs()) * 2.2;
            } else if (0.0..7.0).contains(&gap) && aside.abs() < 0.9 && speed > v.length() - 0.3 {
                lane -= aside.signum() * 1.3;
            }
        }
        let lane = lane.clamp(0.8 - self.half, self.half - 0.8);
        let goal = Vec2::new(self.mid(look) + lane, look) - at;
        let way = s.velocity.x.atan2(s.velocity.z);
        let off = wrap(goal.x.atan2(goal.y) - way);
        // What the bend itself asks for, and back to the line on top of it.
        let turn = (2.6 * off + 5.0 * bend).clamp(-1.3, 1.3);
        // They stay low in the turns too, with their hands before them.
        let tuck = low * (1.0 - 1.5 * turn.abs()).max(0.45);
        Wish { turn: turn / (1.0 - 0.6 * tuck), tuck, ..Wish::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rider::Rider;
    use crate::ski::Skis;
    use foreplay_motion::duo::Build;
    use crate::slope::Slope;
    use foreplay_snow::cover::Cover;

    /// Over tops and through hollows the snow is right under their boots.
    #[test]
    fn skis_lie_on_the_rollers() {
        const DT: f32 = 1.0 / 60.0;
        let slope = Slope { cross: Some(Cross::RUN), ..Slope::groomed(15.0) };
        let mut cover = Cover::new(0.05);
        let mut r = Rider::new(Build::plain(1.78), Skis::PISTE, &slope, &cover, (-1.5, 0.0), 0.0);
        let mut most = 0.0f32;
        while r.skier.at.z < 38.0 {
            let wish = if r.skier.at.z < 0.5 { Wish { tuck: 0.55, ..Wish::default() } } else { Cross::RUN.ride(&r.skier, -1.5, 0.6, &[]) };
            r.step(DT, &wish, &slope, &mut cover);
            if r.skier.air == 0.0 {
                most = r.now.skis.iter().map(|s| (cover.top(&slope, s.at.x, s.at.z) - s.at.y).abs()).fold(most, f32::max);
            }
        }
        println!("under a boot at most {:.0} mm off the snow", 1000.0 * most);
        assert!(most < 0.02);
    }

    /// Four push off out of the gate, go down the whole course on it, on their feet and without going through each
    /// other.
    #[test]
    fn four_race_down_it() {
        const DT: f32 = 1.0 / 60.0;
        let slope = Slope { cross: Some(Cross::RUN), ..Slope::groomed(13.0) };
        let mut cover = Cover::new(0.05);
        let lanes = [-2.7, -0.9, 0.9, 2.7];
        let mut all: Vec<Rider> = lanes
            .iter()
            .enumerate()
            .map(|(k, x)| Rider::new(Build::plain(1.70 + 0.04 * k as f32), Skis::PISTE, &slope, &cover, (*x, -1.5), 0.0))
            .collect();
        let (mut near, mut far, mut fast) = (f32::INFINITY, 0.0f32, 0.0f32);
        let mut done = [0.0f32; 4];
        for i in 0..(24.0 / DT) as usize {
            let at: Vec<_> = all.iter().map(|r| (r.skier.at, r.skier.velocity)).collect();
            for (k, r) in all.iter_mut().enumerate() {
                if done[k] > 0.0 {
                    continue;
                }
                let mates: Vec<_> = at.iter().enumerate().filter(|(j, _)| *j != k && done[*j] == 0.0).map(|(_, a)| *a).collect();
                let wish = Cross::RUN.ride(&r.skier, lanes[k], [1.0, 0.7, 0.85, 0.6][k], &mates);
                r.step(DT, &wish, &slope, &mut cover);
                let s = &r.skier;
                assert!(r.tumble.is_none() && s.at.is_finite());
                far = far.max(Cross::RUN.off(s.at.x, s.at.z).abs());
                fast = fast.max(s.speed());
                near = mates.iter().map(|m| m.0.distance(s.at)).fold(near, f32::min);
                if s.at.z > 185.0 {
                    done[k] = i as f32 * DT;
                }
                if i % 60 == 0 {
                    println!("{k} {:4.1} s z {:5.1} off {:4.1} {:4.1} m/s edge {:.2} load {:.2} air {:.2}", i as f32 * DT, s.at.z, Cross::RUN.off(s.at.x, s.at.z), s.speed(), s.edge, s.load, s.air);
                }
            }
        }
        println!("down after {done:.1?}, nearest {near:.2} m, furthest out {far:.1} m, fastest {fast:.1} m/s");
        assert!(done.iter().all(|d| *d > 0.0) && near > 0.9 && far < 6.3 && fast > 12.0);
    }
}
