// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Real skin on a real floor. A motion knows how high a wrist is when the
//! hand carries weight, but one palm is thicker than another, and one head
//! higher: here what carries weight is put on the floor (`y` = 0) with their
//! own skin, and nothing goes through it.
//!
//! Costs two poses of the bones and the places of about a thousand points of
//! the skin.

use crate::using::User;
use crate::{Person, PersonError, PoseSpec};
use bevy_math::Vec3;
use foreplay_motion::using::Now;

/// Left foot, right foot, left hand, right hand, head and trunk.
const PARTS: usize = 5;
const TRUNK: usize = 4;
/// Half of a correction is made in so many seconds.
const HALF: f32 = 0.04;
/// The trunk is put down when it carries weight and is no higher than this (m).
const NEAR: f32 = 0.16;
/// The crown rests on the floor when the motion has it lower than this (m).
const RESTS: f32 = 0.045;
/// Nobody is put down faster than this (m/s): that is a drop from 7 cm.
const SINKS: f32 = 1.2;

/// A point of the skin and the bones it goes with.
#[derive(Clone, Copy, Debug)]
struct Point {
    rest: Vec3,
    bones: [u32; 4],
    shares: [f32; 4],
}

/// Keeps somebody's own hands, feet, head and back on the floor.
#[derive(Clone, Debug)]
pub struct Lands {
    points: [Vec<Point>; PARTS],
    /// How far each part is lifted off where the motion has it (m).
    lifts: [f32; PARTS],
    /// Nothing was shown yet.
    fresh: bool,
}

impl Lands {
    /// Finds the skin of `person` that can touch the floor.
    #[must_use]
    pub fn new(person: &Person) -> Self {
        let bones = crate::mover::body_bones(person);
        // Which part a bone belongs to: that of the first of these above it.
        let part = |mut b: usize| loop {
            let name = bones[b].name.as_str();
            let side = usize::from(name.ends_with(".R"));
            if name.starts_with("talus") {
                return Some(side);
            } else if name.starts_with("carpal_proximal") {
                return Some(2 + side);
            } else if ["tibia", "ulna", "radius"].iter().any(|n| name.starts_with(n)) {
                return None;
            }
            match bones[b].parent {
                Some(p) => b = p,
                None => return Some(TRUNK),
            }
        };
        let parts: Vec<Option<usize>> = (0..bones.len()).map(part).collect();
        let mut points: [Vec<Point>; PARTS] = Default::default();
        // Fingertips and the crown are small: every point there, few elsewhere.
        for (i, rest) in person.rest_skin().iter().enumerate() {
            let of = person.body.bones[i];
            let Some(p) = parts[of[0] as usize] else { continue };
            if p != TRUNK || i % 4 == 0 {
                points[p].push(Point { rest: Vec3::from(*rest), bones: of, shares: person.body.weights[i] });
            }
        }
        Self { points, lifts: [0.0; PARTS], fresh: true }
    }

    /// The pose for `now` with what is `on` the floor on it: feet, hands,
    /// then head or trunk, as [`foreplay_motion::breaking`] tells it. `now`
    /// is moved along, so that everything else fits.
    ///
    /// # Errors
    /// As [`Person::pose`].
    pub fn pose(&mut self, person: &Person, user: &mut User, now: &mut Now, on: [bool; PARTS], dt: f32) -> Result<PoseSpec, PersonError> {
        let low = self.lowest(person, &user.pose(now))?;
        let share = if self.fresh { 1.0 } else { 1.0 - (-dt * std::f32::consts::LN_2 / HALF).exp() };
        let first = std::mem::take(&mut self.fresh);
        for k in 0..TRUNK {
            let want = if on[k] { -low[k] } else { (-low[k]).max(0.0) };
            self.lifts[k] = (self.lifts[k] + (want - self.lifts[k]) * share).max(-low[k]);
        }
        // The body goes with what carries it.
        let held: Vec<f32> = (0..TRUNK).filter(|k| on[*k]).map(|k| self.lifts[k]).collect();
        // A knee on the floor is no reason to lie down, and a head that only
        // rests there bears no weight, but is there all the same.
        let names = &user.able.build.sk.names;
        let crown = names.iter().position(|n| n == "HeadEnd").map_or(f32::MAX, |j| now.body.pos[j].y);
        let want = if (on[TRUNK] && low[TRUNK] < NEAR) || crown < RESTS {
            -low[TRUNK]
        } else if held.is_empty() {
            self.lifts[TRUNK]
        } else {
            held.iter().sum::<f32>() / held.len() as f32
        };
        // A head on its way down is not picked up again.
        let want = if crown < 2.0 * RESTS { want.min(self.lifts[TRUNK]) } else { want };
        let step = ((want - self.lifts[TRUNK]) * share).max(if first { f32::MIN } else { -SINKS * dt });
        self.lifts[TRUNK] = (self.lifts[TRUNK] + step).max(-low[TRUNK]);
        for (p, name) in now.body.pos.iter_mut().zip(names) {
            let side = usize::from(name.starts_with("Right"));
            let k = match name {
                n if n.contains("Foot") || n.contains("Toe") => side,
                n if n.contains("Hand") => 2 + side,
                _ => TRUNK,
            };
            p.y += self.lifts[k];
        }
        Ok(user.pose(now))
    }

    /// How high the lowest skin of each part is (m).
    ///
    /// # Errors
    /// As [`Person::pose`].
    pub fn lowest(&self, person: &Person, pose: &PoseSpec) -> Result<[f32; PARTS], PersonError> {
        let mats = person.bone_matrices(pose)?;
        let high = |p: &Point| -> f32 {
            p.bones.iter().zip(p.shares).map(|(b, w)| {
                let [x, y, z, up] = mats[*b as usize][1];
                w * (x * p.rest.x + y * p.rest.y + z * p.rest.z + up)
            }).sum()
        };
        Ok(std::array::from_fn(|k| self.points[k].iter().map(high).fold(f32::MAX, f32::min)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_motion::breaking::{Breaking, Round};

    /// Whoever it is: planted hands, feet and heads are on the floor, and
    /// nothing is under it.
    #[test]
    fn real_skin_is_on_the_floor() {
        for n in [1, 2, 5, 6] {
            let person = Person::random(n).unwrap();
            let mut user = User::new(&person).unwrap();
            let mut lands = Lands::new(&person);
            let breaking = Breaking::new(&user.able.build.sk).unwrap();
            for round in [Round::Footwork, Round::HandHops, Round::Headspin, Round::OneHand] {
                lands.fresh = true;
                let mut off = vec![];
                let mut stood = [0; PARTS];
                for i in 0..180 {
                    let mut now = Now::default();
                    let on = breaking.pose(round, 1.0 + i as f32 / 30.0, &mut now.body);
                    let spec = lands.pose(&person, &mut user, &mut now, on, 1.0 / 30.0).unwrap();
                    let skin = person.pose(&spec).unwrap();
                    let low = lands.lowest(&person, &spec).unwrap();
                    let all = skin.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
                    assert!(all > -0.045, "{n} {round:?} {i}: {all} m under the floor");
                    for k in 0..PARTS {
                        stood[k] = if on[k] { stood[k] + 1 } else { 0 };
                        if stood[k] > 5 {
                            off.push(low[k].abs());
                        }
                    }
                }
                off.sort_by(f32::total_cmp);
                let most = off[off.len() * 9 / 10];
                assert!(most < 0.015, "{n} {round:?}: {most} m off the floor");
            }
        }
    }
}
