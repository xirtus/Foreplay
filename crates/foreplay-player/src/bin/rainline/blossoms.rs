// SPDX-License-Identifier: MPL-2.0

//! Naked ladies in bloom, and the hummingbirds and monarchs that live off them.
//!
//! Bare stems with a crown of pink trumpets, grown wild along this coast, are
//! what Anna's hummingbird drinks from at the end of the summer. Flora grows
//! the flowers and Fauna the rest; this file sets them out and sends each
//! bird from trumpet to trumpet, and each butterfly to a crown to sit on.

use bevy_math::{Quat, Vec2, Vec3};
use foreplay_fauna::butterfly::{self, Flutter};
use foreplay_fauna::hummingbird::{self, Hover};
use foreplay_fauna::{Body, Vertex};
use foreplay_flora::flowers::{
    FlowerLod, FlowerOrgan, FlowerRecipe, FlowerSpecies, FlowerWind, grow_flower,
};
use std::f32::consts::TAU;

/// Stems in a clump.
const STEMS: usize = 9;
/// Different stems that are grown; the rest are these, turned.
const SORTS: usize = 3;
/// Somebody closer than this is too close.
const SHY: f32 = 1.3;
/// Monarchs for a clump.
const MONARCHS: usize = 2;

/// One stem in flower.
struct Stem {
    foot: Vec3,
    sort: usize,
    yaw: f32,
}

/// What a kind of stem looks like, and where its trumpets open.
struct Sort {
    body: Body,
    mouths: Vec<Vec3>,
}

/// A bird, and what it is at.
struct Sipper {
    bird: Hover,
    /// The stem and the trumpet it is at or on its way to.
    flower: (usize, usize),
    /// Seconds left of what it does now.
    left: f32,
    now: Now,
    dice: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Now {
    /// On its way to just before the flower.
    Coming,
    /// Its bill in it.
    Drinking,
    /// Backing out.
    Leaving,
    /// Up and away, for a look round.
    Away,
}

/// A monarch, the trumpet it wants, and how long it sits there yet.
struct Sitter {
    one: Flutter,
    flower: (usize, usize),
    left: f32,
    dice: u32,
}

pub(super) struct Blossoms {
    sorts: Vec<Sort>,
    stems: Vec<Stem>,
    birds: Vec<Sipper>,
    monarchs: Vec<Sitter>,
    /// The joints of a bird and of a monarch.
    rest: [Vec<Vec3>; 2],
    time: f32,
    /// Under snow there are neither.
    pub(super) winter: bool,
}

fn sort(seed: u64) -> Sort {
    let plant = grow_flower(&FlowerRecipe::new(FlowerSpecies::NakedLady, seed));
    let mesh = plant.mesh(FlowerLod::Close, FlowerWind::still());
    let vertices = mesh.vertices.iter().map(|v| Vertex {
        pos: v.position,
        normal: v.normal,
        colour: Vec3::from(v.color) * Vec3::new(0.94, 0.72, 0.86),
        rough: 0.62,
        // Thin: lit from the side that is looked at.
        hair: -1.0,
        grain: Vec3::Y,
        loose: 0.0,
        bones: [0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
    });
    // The trumpets open where the stamens end, all round the crown.
    let tips = || {
        let ends = mesh.vertices.iter();
        ends.filter(|v| v.organ == FlowerOrgan::Stamen)
            .map(|v| v.position)
    };
    let mid = tips().sum::<Vec3>() / tips().count().max(1) as f32;
    let mouths = (0..8)
        .filter_map(|k| {
            let way = Vec2::from_angle(k as f32 * TAU / 8.0);
            let out = |p: &Vec3| (p.x - mid.x) * way.x + (p.z - mid.z) * way.y;
            tips().max_by(|a, b| out(a).total_cmp(&out(b)))
        })
        .collect();
    let mut body = Body::default();
    body.vertices = vertices.collect();
    body.indices.clone_from(&mesh.indices);
    body.rest = vec![Vec3::ZERO];
    Sort { body, mouths }
}

impl Stem {
    /// How the air bends it.
    fn turn(&self, time: f32) -> Quat {
        let t = time + self.foot.x * 0.7;
        let lean = 0.012 * (t * 1.3).sin() + 0.006 * (t * 3.7 + self.yaw).sin();
        Quat::from_rotation_z(-0.02 + lean) * Quat::from_rotation_y(self.yaw)
    }
}

/// The next throw, 0 to 1.
fn roll(dice: &mut u32) -> f32 {
    *dice = dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*dice >> 8) as f32 / 16_777_216.0
}

impl Blossoms {
    /// How much the flowers stand in the way from an eye to a place, for pictures: 6 for one
    /// right before the eye, less for one far from it.
    pub(super) fn hides(&self, eye: Vec3, at: Vec3) -> f32 {
        let way = at - eye;
        let near = self.stems.iter().filter_map(|s| {
            let p = s.foot + Vec3::Y * 0.7;
            let t = ((p - eye).dot(way) / way.length_squared()).clamp(0.0, 1.0);
            // What is close hides more to its sides.
            let off = p.distance(eye + way * t) - 0.3 * (p - eye).dot(way).max(0.0) / way.length();
            (p.distance(at) < 1.5 * way.length() && t > 0.0 && t < 0.9 && off < 0.25)
                .then_some(6.0 * (1.0 - 0.7 * t))
        });
        near.sum()
    }

    /// A clump at each of `places`, on the ground that `height` gives, and a bird
    /// for each but one.
    pub(super) fn new(places: &[Vec2], height: impl Fn(Vec2) -> f32) -> Self {
        let sorts: Vec<Sort> = (0..SORTS as u64).map(|k| sort(7 + 12 * k)).collect();
        let mut stems = Vec::new();
        for (c, place) in places.iter().enumerate() {
            for k in 0..STEMS {
                let turned = k as f32 * 2.399 + c as f32;
                let at = *place + Vec2::from_angle(turned) * 0.19 * (k as f32).sqrt();
                stems.push(Stem {
                    foot: Vec3::new(at.x, height(at) - 0.01, at.y),
                    sort: (k + c) % SORTS,
                    yaw: turned * 1.7,
                });
            }
        }
        let mut all = Self {
            sorts,
            stems,
            birds: Vec::new(),
            monarchs: Vec::new(),
            rest: [Vec::new(), Vec::new()],
            time: 0.0,
            winter: false,
        };
        // One clump is always free to go to.
        for c in 0..places.len().saturating_sub(1) {
            let flower = (c * STEMS, c);
            let at = all.mouth(flower) + Vec3::new(1.0, 0.4, 0.6);
            all.birds.push(Sipper {
                bird: Hover::new(at, 0.0, 3.0 * c as f32),
                flower,
                left: 0.0,
                now: Now::Coming,
                dice: 4111 * (c as u32 + 1),
            });
        }
        for k in 0..places.len() * MONARCHS {
            let flower = (k * STEMS / MONARCHS, 3 * k);
            let at = all.mouth(flower) + Vec3::new(0.5, 0.5, -0.8);
            all.monarchs.push(Sitter {
                one: Flutter::new(butterfly::Kind::Monarch, at, k as f32, 1.7 * k as f32),
                flower,
                left: 6.0,
                dice: 9203 * (k as u32 + 1),
            });
        }
        all
    }

    /// The bodies all the birds and all the monarchs share.
    pub(super) fn grow() -> [Body; 2] {
        [
            hummingbird::grow(hummingbird::Kind::Anna),
            butterfly::grow(butterfly::Kind::Monarch),
        ]
    }

    /// Everything here that is drawn: the birds and the monarchs, each with the
    /// body of their kind, and the stems.
    pub(super) fn bodies<'a>(
        &'a mut self,
        [bird, monarch]: [&'a Body; 2],
    ) -> impl Iterator<Item = &'a Body> {
        self.rest = [bird.rest.clone(), monarch.rest.clone()];
        let stems = self.stems.iter().map(|s| &self.sorts[s.sort].body);
        let monarchs = self.monarchs.iter().map(move |_| monarch);
        self.birds
            .iter()
            .map(move |_| bird)
            .chain(monarchs)
            .chain(stems)
    }

    pub(super) fn bones(&self) -> usize {
        self.birds.len() * self.rest[0].len()
            + self.monarchs.len() * self.rest[1].len()
            + self.stems.len()
    }

    /// Every bone as a turn and a shift from where it is at rest.
    pub(super) fn poses(&self) -> impl Iterator<Item = ([f32; 4], [f32; 4])> {
        // In winter they are not there: far under the ground.
        let down = Vec3::Y * if self.winter { -500.0 } else { 0.0 };
        let birds = self.birds.iter().map(|b| (b.bird.pose(), &self.rest[0]));
        let monarchs = self.monarchs.iter();
        let monarchs = monarchs.map(|m| (m.one.pose(), &self.rest[1]));
        let flyers = birds.chain(monarchs).flat_map(move |(pose, rest)| {
            let joints = pose.joints.into_iter().zip(rest);
            joints.map(move |((turn, start), &rest)| {
                let shift = start - turn * rest + down;
                (turn.to_array(), shift.extend(0.0).to_array())
            })
        });
        let stems = self.stems.iter().map(move |s| {
            let shift = s.foot + down;
            (s.turn(self.time).to_array(), shift.extend(0.0).to_array())
        });
        flyers.chain(stems)
    }

    /// Where the trumpet opens.
    fn mouth(&self, (stem, k): (usize, usize)) -> Vec3 {
        let s = &self.stems[stem];
        let mouths = &self.sorts[s.sort].mouths;
        let p = mouths.get(k % mouths.len().max(1)).copied();
        s.foot + s.turn(self.time) * p.unwrap_or(Vec3::Y * 0.6)
    }

    /// Where each bird is, which way it looks, and whether it drinks.
    pub(super) fn birds(&self) -> impl Iterator<Item = (Vec3, f32, bool)> {
        self.birds
            .iter()
            .map(|b| (b.bird.at, b.bird.yaw, b.now == Now::Drinking))
    }

    /// On by `dt` seconds, with somebody's eyes at `player`.
    pub(super) fn step(&mut self, dt: f32, player: Option<Vec3>) {
        self.time += dt;
        for i in 0..self.birds.len() {
            let taken: Vec<usize> = (0..self.birds.len())
                .filter(|&k| k != i)
                .map(|k| self.birds[k].flower.0 / STEMS)
                .collect();
            let near = player.is_some_and(|p| p.distance(self.birds[i].bird.at) < SHY);
            let mouth = self.mouth(self.birds[i].flower);
            let stem = &self.stems[self.birds[i].flower.0];
            // It comes from outside, never through the crown.
            let axis = stem.foot.with_y(mouth.y);
            let from = axis + (mouth - axis).normalize_or(Vec3::X) * 9.0;
            // Past the anthers, into the throat.
            let throat = mouth.lerp(axis, 0.18);
            let sip = Hover::before(throat, from);
            let off = (from - axis).normalize_or(Vec3::X);
            let clear = sip + off * 0.16 + Vec3::Y * 0.02;
            let clumps = self.stems.len() / STEMS;
            let b = &mut self.birds[i];
            b.left -= dt;
            let restless = b.now == Now::Leaving && b.left <= 0.0 && roll(&mut b.dice) < 0.16;
            if near && b.now != Now::Away {
                (b.now, b.left) = (Now::Away, 3.0 + 3.0 * roll(&mut b.dice));
            }
            let place = match b.now {
                Now::Coming if b.bird.at.distance(clear) < 0.03 => {
                    (b.now, b.left) = (Now::Drinking, 1.6 + 2.4 * roll(&mut b.dice));
                    sip
                }
                // Over the flowers, and down before the one it wants.
                Now::Coming => {
                    let far = (b.bird.at - clear).with_y(0.0).length();
                    clear + Vec3::Y * (0.6 * (far - 0.1)).clamp(0.0, 0.35)
                }
                Now::Drinking if b.left > 0.0 => sip,
                Now::Drinking => {
                    (b.now, b.left) = (Now::Leaving, 0.45);
                    clear
                }
                Now::Leaving if b.left > 0.0 => clear,
                Now::Leaving if restless => {
                    (b.now, b.left) = (Now::Away, 2.0 + 4.0 * roll(&mut b.dice));
                    clear
                }
                Now::Away if b.left > 0.0 => {
                    let round = Vec2::from_angle(i as f32 * 2.4 + self.time * 0.35);
                    axis + Vec3::new(round.x * 2.6, 2.3, round.y * 2.6)
                }
                Now::Leaving | Now::Away => {
                    let mut clump = b.flower.0 / STEMS;
                    if b.now == Now::Away {
                        // Off to another clump, if nobody has it.
                        let next = (clump + 1 + (roll(&mut b.dice) * 2.0) as usize) % clumps;
                        clump = if taken.contains(&next) { clump } else { next };
                    }
                    let stem = clump * STEMS + (roll(&mut b.dice) * STEMS as f32) as usize % STEMS;
                    b.flower = (stem, (roll(&mut b.dice) * 8.0) as usize);
                    b.now = Now::Coming;
                    clear
                }
            };
            let look = if b.now == Now::Away { place } else { mouth };
            b.bird.step(dt, place, look);
        }
        for i in 0..self.monarchs.len() {
            let mouth = self.mouth(self.monarchs[i].flower);
            // On the petals, a little in from where they open.
            let foot = self.stems[self.monarchs[i].flower.0].foot;
            let seat = mouth.lerp(foot.with_y(mouth.y), 0.22) + Vec3::Y * 0.022;
            let m = &mut self.monarchs[i];
            m.one.step(dt, seat, true);
            let near = player.is_some_and(|p| p.distance(m.one.at) < 0.7 * SHY);
            if m.one.sits >= 1.0 {
                m.left -= dt;
            }
            if m.left < 0.0 || near && m.one.sits > 0.0 {
                m.left = 5.0 + 14.0 * roll(&mut m.dice);
                let far = near || roll(&mut m.dice) < 0.3;
                let clump = if far {
                    (roll(&mut m.dice) * self.stems.len() as f32) as usize / STEMS
                } else {
                    m.flower.0 / STEMS
                };
                let stem = clump * STEMS + (roll(&mut m.dice) * STEMS as f32) as usize % STEMS;
                m.flower = (stem, (roll(&mut m.dice) * 8.0) as usize);
            }
        }
    }

    /// Where each monarch is, which way it looks, and whether it sits.
    pub(super) fn monarchs(&self) -> impl Iterator<Item = (Vec3, f32, bool)> {
        self.monarchs
            .iter()
            .map(|m| (m.one.at, m.one.yaw, m.one.sits >= 1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hummingbirds_drink_from_every_side_and_leave_when_crowded() {
        let places = [Vec2::ZERO, Vec2::new(9.0, 3.0), Vec2::new(-7.0, 4.0)];
        let mut all = Blossoms::new(&places, |p| 0.05 * p.x);
        assert_eq!(all.sorts.iter().filter(|s| s.mouths.len() == 8).count(), 3);
        let mut visited = std::collections::HashSet::new();
        for _ in 0..60 * 240 {
            all.step(1.0 / 60.0, None);
            for b in &all.birds {
                assert!(b.bird.at.y > 0.05 * b.bird.at.x + 0.2, "{:?}", b.bird.at);
                if b.now == Now::Drinking && b.left < 0.5 {
                    visited.insert(b.flower);
                    let off = all.mouth(b.flower) - b.bird.at;
                    assert!(off.length() < 0.04, "its bill is {off} out");
                }
            }
        }
        let size = |s: &Sort| s.body.indices.len() / 3;
        println!(
            "triangles of a stem: {:?}",
            all.sorts.iter().map(size).collect::<Vec<_>>()
        );
        assert!(all.monarchs.iter().any(|m| m.one.sits >= 1.0));
        assert!(visited.len() > 40, "only {} flowers", visited.len());
        let at = all.birds[0].bird.at;
        for _ in 0..90 {
            all.step(1.0 / 60.0, Some(at));
        }
        assert!(all.birds[0].bird.at.distance(at) > SHY);
    }
}
