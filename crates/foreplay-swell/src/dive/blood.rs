// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Who bleeds, and from where. Ombre mixes the blood into the water; here a
//! wound stays on the skin it was made in, beats, and closes, and the bodies
//! near it stir the cloud.

use super::life::{Animal, Zoo};
use super::site::Site;
use crate::look::{Leak, Stain};
use crate::wave::ease;
use bevy_math::{Mat3, Quat, Vec2, Vec3, Vec3Swizzles};
use foreplay_ombre::cloud::{Mover, Spring};
use foreplay_ombre::fat::{Oil, rise};
use foreplay_ombre::stuff::Water;
use foreplay_ombre::trail::{PATCHES, Slick};
use std::collections::HashMap;

/// A second in which hearts beat this often (1/s), in radians.
const HEART: f32 = 5.6;
/// How long a cloud is still there after the last wound in it has closed (s).
const LINGERS: f32 = 45.0;
/// Clouds at once.
pub const STAINS: usize = 2;
/// Wounds of the diver and of the sharks count from here, the small animals below.
const SHARKS: usize = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Of {
    /// One of the small animals, and which corner of its skin.
    Fish(usize, usize),
    Shark(usize, usize),
    /// Out from the middle of the chest, as the diver lies: right, up, ahead.
    Diver(Vec3),
    /// Nobody any more: only blood in the water.
    Sea(Vec3),
}

#[derive(Clone, Copy, Debug)]
struct Wound {
    of: Of,
    age: f32,
    lasts: f32,
    /// At first, m³/s.
    flow: f32,
    hole: f32,
    /// How hard it squirts, m/s.
    hard: f32,
    /// Oil at first, m³/s: a shark's liver fills most of its belly, and a good half of it is oil.
    oil: f32,
    last: Option<Vec3>,
    stain: u32,
}

/// Everybody who can bleed or stir, as they are now.
#[derive(Clone, Copy, Debug)]
pub struct Bodies<'a> {
    pub zoo: &'a Zoo,
    pub fish: &'a [Animal],
    pub sharks: &'a [super::shark::Shark],
    /// Chest and both fins, and how the diver lies.
    pub diver: [Vec3; 3],
    pub lies: Quat,
}

#[derive(Clone, Debug)]
pub struct Blood {
    all: Vec<Wound>,
    stains: Vec<Stain>,
    until: HashMap<u32, f32>,
    /// Where the bodies' joints were at the last picture.
    before: HashMap<usize, Vec<Vec3>>,
    count: u32,
    time: f32,
    /// Oil on its way up: when it is there, where, how much.
    rising: Vec<(f32, Vec2, f32)>,
    /// And the film it makes.
    slick: Slick,
}

/// Radius of the hole the oil runs out of (m), and of a middling drop.
const SEEP: (f32, f32) = (0.0021, 0.0032);

impl Default for Blood {
    fn default() -> Self {
        let slick = Slick::new(Oil::LIVER, Water::SEA);
        Self { all: Vec::new(), stains: Vec::new(), until: HashMap::new(), before: HashMap::new(), count: 0, time: 0.0, rising: Vec::new(), slick }
    }
}

impl Blood {
    fn open(&mut self, at: Vec3, w: Wound) {
        // into a cloud that is there already, or into a new one, at the cost of the oldest
        let near = self.stains.iter().find(|s| s.centre.distance(at) < 1.4).map(|s| s.id);
        let stain = near.unwrap_or_else(|| {
            if self.stains.len() >= STAINS {
                self.stains.remove(0);
            }
            self.count += 1;
            self.stains.push(Stain { id: self.count, centre: at, ..Default::default() });
            self.count
        });
        self.until.insert(stain, self.time + w.lasts + LINGERS);
        self.all.push(Wound { stain, ..w });
    }

    /// A spear that flies along `way` goes at `at` into the skin of a shark or of a fish.
    pub fn pierced(&mut self, zoo: &Zoo, who: &Animal, shark: bool, id: usize, at: Vec3, way: Vec3) {
        let corner = who.entry(zoo, at, way);
        let w = if shark {
            // the liver lies from the gills to the belly fins
            let (front, back) = (who.spot(zoo, 0.24), who.spot(zoo, 0.52));
            let along = ((at - front).dot(back - front) / (back - front).length_squared()).clamp(0.0, 1.0);
            let deep = at.distance(front.lerp(back, along)) < 0.13 * zoo.kind(who.who).long * who.size;
            Wound { of: Of::Shark(id, corner), age: 0.0, lasts: 16.0, flow: 2.0e-4, hole: 0.008, hard: 0.9, oil: if deep { 1.4e-5 } else { 0.0 }, last: None, stain: 0 }
        } else {
            Wound { of: Of::Fish(id, corner), age: 0.0, lasts: 7.0, flow: 1.4e-5, hole: 0.004, hard: 0.35, oil: 0.0, last: None, stain: 0 }
        };
        self.open(at, w);
    }

    /// Teeth at `at` in the diver, whose chest is at `chest`.
    pub fn bitten(&mut self, chest: Vec3, lies: Quat, at: Vec3) {
        let out = (lies.inverse() * (at - chest)).with_z(0.0).normalize_or(Vec3::Y);
        for k in [-1.0, 0.0, 1.0] {
            let of = Of::Diver(out * 0.155 + Vec3::new(0.0, 0.0, 0.07 * k - 0.10));
            self.open(at, Wound { of, age: 0.0, lasts: 34.0, flow: 3.0e-5, hole: 0.007, hard: 0.35, oil: 0.0, last: None, stain: 0 });
        }
    }

    /// Something small was eaten at `at`.
    pub fn eaten(&mut self, at: Vec3) {
        self.open(at, Wound { of: Of::Sea(at), age: 0.0, lasts: 0.9, flow: 7.0e-5, hole: 0.035, hard: 0.5, oil: 0.0, last: None, stain: 0 });
    }

    /// The small animal `id` is somebody else from now on.
    pub fn healed(&mut self, id: usize) {
        self.all.retain(|w| !matches!(w.of, Of::Fish(k, _) if k == id));
    }

    pub fn clear(&mut self) {
        self.all.clear();
        self.stains.clear();
        self.rising.clear();
        self.slick.patches.clear();
    }

    /// `much` m³ of oil come up at `at`.
    pub fn spill(&mut self, at: Vec3, much: f32) {
        self.slick.feed(at.xz(), much);
    }

    /// The film of oil on the sea, patch by patch, as Ombre's sheen wants it.
    #[must_use]
    pub fn film(&self) -> [[f32; 4]; PATCHES] {
        self.slick.raw()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.stains.is_empty() && self.rising.is_empty() && self.slick.patches.is_empty()
    }

    #[must_use]
    pub fn newest(&self) -> Option<Vec3> {
        self.stains.last().map(|s| s.centre)
    }

    /// What the water gets in the next `dt` seconds, cloud by cloud.
    pub fn flows(&mut self, site: &Site, time: f32, dt: f32, b: &Bodies<'_>) -> &[Stain] {
        self.time = time;
        for s in &mut self.stains {
            s.springs.clear();
            s.movers.clear();
            s.leaks.clear();
        }
        for w in &mut self.all {
            w.age += dt;
            let found = match w.of {
                Of::Fish(k, c) => b.fish.get(k).map(|a| a.corner(b.zoo, c)),
                Of::Shark(k, c) => b.sharks.get(k).map(|s| s.body.corner(b.zoo, c)),
                Of::Diver(o) => Some((b.diver[0] + b.lies * o, b.lies * o.with_z(0.0).normalize_or(Vec3::Y))),
                Of::Sea(at) => Some((at, Vec3::Y)),
            };
            let (Some((at, out)), Some(s)) = (found, self.stains.iter_mut().find(|s| s.id == w.stain)) else {
                w.age = w.lasts;
                continue;
            };
            let going = w.last.map_or(Vec3::ZERO, |l| (at - l) / dt.max(1e-4));
            w.last = Some(at);
            // somebody who was put elsewhere did not swim there
            let going = if going.length() > 14.0 { Vec3::ZERO } else { going };
            let left = (-3.0 * w.age / w.lasts).exp() * ease(1.0, 0.85, w.age / w.lasts);
            let beat = 0.35 + 1.3 * (0.5 + 0.5 * (w.age * HEART).sin()).powi(3);
            s.springs.push(Spring { at: at + out * 0.012, velocity: out * w.hard * beat * (0.3 + 0.7 * left), radius: w.hole, flow: w.flow * left * beat, stuff: usize::from(matches!(w.of, Of::Diver(_))), going });
            s.centre = at;
            if w.oil > 0.0 {
                let flow = w.oil * left;
                s.leaks.push(Leak { at: at + out * 0.01, velocity: going * 0.6 + out * 0.25, radius: SEEP.0, flow });
                let there = time + (-at.y).max(0.0) / rise(SEEP.1, &Water::SEA, &Oil::LIVER);
                match self.rising.last_mut().filter(|r| there - r.0 < 0.4 && r.1.distance(at.xz()) < 0.3) {
                    Some(r) => r.2 += flow * dt,
                    None => self.rising.push((there, at.xz(), flow * dt)),
                }
            }
        }
        let slick = &mut self.slick;
        self.rising.retain(|(there, at, much)| {
            if *there <= time {
                slick.feed(*at, *much);
            }
            *there > time
        });
        slick.step(dt, |_| Vec2::new(0.035, 0.015));
        self.all.retain(|w| w.age < w.lasts);

        // bodies: a row of balls each, and how fast every one of them goes
        let mut bodies: Vec<(usize, Vec<Vec3>, Vec<f32>)> = Vec::new();
        for (k, s) in b.sharks.iter().enumerate() {
            let size = b.zoo.kind(s.body.who).long * s.body.size;
            bodies.push((SHARKS + k, s.body.spine(b.zoo), [0.022, 0.070, 0.078, 0.045, 0.018].map(|r| r * size).to_vec()));
        }
        let [chest, one, other] = b.diver;
        let hips = chest - b.lies * Vec3::Z * 0.45;
        for (k, fin) in [one, other].into_iter().enumerate() {
            bodies.push((SHARKS - 2 + k, vec![chest + b.lies * Vec3::Z * 0.22, chest, hips, fin], vec![0.10, 0.17, 0.13, 0.07]));
        }
        let mut before = HashMap::new();
        for (id, at, round) in bodies {
            let old = self.before.get(&id).filter(|o| o.len() == at.len());
            for i in 1..at.len() {
                let mid = (at[i] + at[i - 1]) * 0.5;
                let v = old.map_or(Vec3::ZERO, |o| (mid - (o[i] + o[i - 1]) * 0.5) / dt.max(1e-4));
                if v.length() > 14.0 {
                    continue;
                }
                for s in self.stains.iter_mut().filter(|s| s.centre.distance(mid) < 3.4 && s.movers.len() < 24) {
                    // as the water sees it, which goes to and fro itself
                    s.movers.push(Mover { from: at[i - 1], to: at[i], radius: [round[i - 1], round[i]], velocity: v - site.water(s.centre, time), grip: 60.0 });
                }
            }
            before.insert(id, at);
        }
        self.before = before;

        let until = &self.until;
        self.stains.retain(|s| until.get(&s.id).is_some_and(|u| *u > time));
        for s in &mut self.stains {
            let at = |v: Vec3| site.water(s.centre + v, time);
            s.drift = at(Vec3::ZERO);
            s.turn = Mat3::from_cols(at(Vec3::X) - s.drift, at(Vec3::Y) - s.drift, at(Vec3::Z) - s.drift);
            s.top = -0.01;
            s.floor = site.over(s.centre, 0.0).y;
            s.fades = ease(14.0, 0.0, self.until[&s.id] - time);
        }
        self.until.retain(|_, u| *u > time);
        &self.stains
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dive::life::Who;
    use crate::dive::world::Dive;

    #[test]
    fn a_wound_stays_where_the_spear_went_in_and_closes() {
        let d = Dive::new("Luca", 200, 0.3, Vec3::new(-22.0, -7.0, 34.0)).expect("a dive");
        let mut sharks = d.sharks.all.clone();
        let shark = &sharks[0].body;
        let middle = shark.spot(&d.zoo, 0.3);
        let side = shark.mover.way().0.cross(Vec3::Y).normalize();
        let mut blood = Blood::default();
        blood.pierced(&d.zoo, shark, true, 0, middle, -side);
        let long = d.zoo.kind(Who::Shark).long * shark.size;
        let mut total = 0.0;
        let dt = 1.0 / 30.0;
        for k in 0..30 * 20 {
            sharks[0].body.mover.put(middle + Vec3::X * 2.0 * k as f32 * dt);
            let b = Bodies { zoo: &d.zoo, fish: &[], sharks: &sharks, diver: [Vec3::ZERO, Vec3::X, Vec3::NEG_X], lies: Quat::IDENTITY };
            let at = sharks[0].body.spot(&d.zoo, 0.3);
            let s = blood.flows(&d.site, 10.0 + k as f32 * dt, dt, &b);
            assert_eq!(s.len(), 1);
            for p in &s[0].springs {
                // on the side it came from, on the skin, and it goes along
                assert!((p.at - at).dot(side) > 0.02 * long && p.at.distance(at) < 0.14 * long, "{} of {long}", p.at - at);
                assert!(k == 0 || (p.going - Vec3::X * 2.0).length() < 0.3, "{}", p.going);
                assert!(p.velocity.dot(side) > 0.0);
                total += p.flow * dt;
            }
            // once it is closed the shark swims away from its cloud
            assert!(s[0].springs.is_empty() || !s[0].movers.is_empty());
            assert!(s[0].movers.len() <= 24);
        }
        assert!((2.0e-4..1.5e-3).contains(&total), "{total} m³");
        assert!(blood.all.is_empty(), "still open");
        let b = Bodies { zoo: &d.zoo, fish: &[], sharks: &[], diver: [Vec3::ZERO; 3], lies: Quat::IDENTITY };
        assert!(blood.flows(&d.site, 100.0, dt, &b).is_empty(), "still in the water");
        // it went into the liver, and by now that oil has come up
        let film = blood.film();
        let much: f32 = film.iter().filter(|p| p[3] > 0.0).map(|p| p[3] * std::f32::consts::PI / (p[2] * p[2]) * 0.5).sum();
        assert!((2.0e-5..2.0e-4).contains(&much), "{much} m³ on the sea");
        blood.clear();
        assert!(blood.is_empty());
    }
}
