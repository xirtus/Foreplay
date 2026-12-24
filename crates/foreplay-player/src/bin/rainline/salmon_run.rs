// SPDX-License-Identifier: MPL-2.0

//! Sockeye salmon in the creek: they hold against the stream where it
//! is just deep enough, change places, and shoot away from whoever steps up to the bank.

use super::ground::river_x;
use super::wildlife::Ground;
use bevy_math::{Vec2, Vec3};
use foreplay_fauna::swim::Swimmer;
use foreplay_fauna::{Body, salmon};

const FISH: usize = 5;
/// Metres of water that one needs under and over it.
const ROOM: f32 = 0.30;
/// Metres a second that the creek carries it down.
const STREAM: f32 = 0.28;
/// How far ahead of its place it aims, so that the stream leaves it there.
const LEAD: f32 = 0.46;

struct Fish {
    one: Swimmer,
    place: Vec2,
    left: f32,
    fright: f32,
    dice: u32,
}

pub(super) struct Run {
    fish: Vec<Fish>,
    /// Where the water is deep enough.
    pools: Vec<Vec2>,
    rest: Vec<Vec3>,
}

fn stream(p: Vec2) -> Vec2 {
    Vec2::new(river_x(p.y + 0.5) - river_x(p.y - 0.5), 1.0).normalize()
}

fn deep(ground: &Ground, p: Vec2) -> f32 {
    let deep = ground.water(p) - ground.at(p);
    if deep.is_finite() { deep } else { 0.0 }
}

/// Whether a whole fish fits here.
fn fits(ground: &Ground, p: Vec2) -> bool {
    let way = stream(p);
    [-0.35, 0.0, 0.35]
        .into_iter()
        .all(|k| deep(ground, p + way * k) > ROOM)
        && [-0.16, 0.16]
            .into_iter()
            .all(|k| deep(ground, p + way.perp() * k) > ROOM)
}

impl Run {
    /// All of them in the largest pool of `[low, high]`.
    /// `light` says how much sun falls on a place.
    pub(super) fn new(
        ground: &Ground,
        [low, high]: [Vec2; 2],
        light: impl Fn(Vec3) -> f32,
    ) -> Self {
        let size = ((high - low) / 0.25).as_ivec2();
        let mut pools: Vec<Vec2> = (0..size.x * size.y)
            .map(|i| low + Vec2::new((i % size.x) as f32, (i / size.x) as f32) * 0.25)
            .filter(|&p| fits(ground, p))
            .collect();
        // Below the falls, where people walk, and not so deep that nobody sees
        // them.
        let shows = |p: &Vec2| p.y > -18.0 && deep(ground, *p) < 0.62;
        if pools.iter().filter(|p| shows(p)).count() > 60 {
            pools.retain(shows);
        }
        // The stretch of the creek with the most of it in the sun.
        let lit: Vec<(Vec2, f32)> = pools
            .iter()
            .map(|&p| (p, light(Vec3::new(p.x, ground.water(p), p.y))))
            .collect();
        let near = |q: Vec2| {
            let some = lit.iter().filter(|p| p.0.distance(q) < 2.2);
            some.map(|p| 0.15 + p.1).sum::<f32>()
        };
        let mid = pools
            .iter()
            .step_by(3)
            .max_by(|a, b| near(**a).total_cmp(&near(**b)))
            .copied()
            .unwrap_or_default();
        pools.retain(|p| p.distance(mid) < 3.6);

        let mut run = Self {
            fish: Vec::new(),
            pools,
            rest: Vec::new(),
        };
        for i in 0..FISH {
            let mut dice = 6133 * (i as u32 + 1);
            let Some(place) = run.choose(ground, usize::MAX, None, &mut dice) else {
                break;
            };
            let way = -stream(place);
            let at = Vec3::new(place.x, run.level(ground, place, i), place.y);
            run.fish.push(Fish {
                one: salmon::swimmer(at, way.x.atan2(way.y), 1.3 * i as f32),
                place,
                left: 5.0 + 4.0 * i as f32,
                fright: 0.0,
                dice,
            });
        }
        run
    }

    /// How high the `i`-th swims.
    fn level(&self, ground: &Ground, p: Vec2, i: usize) -> f32 {
        let (bed, top) = (ground.at(p), ground.water(p));
        if top.is_finite() {
            (top - 0.15 - 0.02 * (i % 4) as f32).max(bed + 0.13)
        } else {
            bed + 0.13
        }
    }

    /// A place apart from the others, away from `scare`.
    fn choose(
        &self,
        ground: &Ground,
        i: usize,
        scare: Option<Vec2>,
        dice: &mut u32,
    ) -> Option<Vec2> {
        let from = self.fish.get(i).map(|f| Vec2::new(f.one.at.x, f.one.at.z));
        let mut best = (f32::MIN, None);
        for _ in 0..24 {
            *dice = dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let p = *self
                .pools
                .get((*dice >> 8) as usize % self.pools.len().max(1))?;
            let apart = self
                .fish
                .iter()
                .enumerate()
                .filter(|&(k, _)| k != i)
                .map(|(_, f)| ((p - f.place) * Vec2::new(1.5, 1.0)).length())
                .fold(0.8, f32::min);
            // They keep together.
            let others = self.fish.iter().enumerate().filter(|&(k, _)| k != i);
            let lone = others.map(|(_, f)| p.distance(f.place)).fold(0.0, f32::max);
            let open = from.is_none_or(|a| {
                let n = (a.distance(p) / 0.3).ceil().max(1.0) as usize;
                (0..=n).all(|k| deep(ground, a.lerp(p, k as f32 / n as f32)) > 0.8 * ROOM)
            });
            let near = from.map_or(0.0, |a| (a.distance(p) - 2.0).max(0.0));
            let shut = if open { 0.0 } else { 4.0 };
            let good = match scare {
                // Away first of all, each for itself.
                Some(s) => 2.0 * s.distance(p) + apart - shut,
                None => {
                    2.0 * apart - 0.5 * (lone - 1.6).max(0.0) + deep(ground, p) - 0.2 * near - shut
                }
            };
            if good > best.0 {
                best = (good, Some(p));
            }
        }
        best.1
    }

    /// As many skins as there are fish.
    pub(super) fn bodies<'a>(&'a mut self, body: &'a Body) -> impl Iterator<Item = &'a Body> {
        self.rest.clone_from(&body.rest);
        self.fish.iter().map(move |_| body)
    }

    pub(super) fn bones(&self) -> usize {
        self.fish.len() * self.rest.len()
    }

    /// Every bone as a turn and a shift from where it is at rest.
    pub(super) fn poses(&self) -> impl Iterator<Item = ([f32; 4], [f32; 4])> {
        self.fish.iter().flat_map(move |f| {
            let joints = f.one.pose().joints.into_iter().zip(&self.rest);
            joints.map(|((turn, start), &rest)| {
                (
                    turn.to_array(),
                    (start - turn * rest).extend(0.0).to_array(),
                )
            })
        })
    }

    pub(super) fn fish(&self) -> impl Iterator<Item = (Vec3, f32)> {
        self.fish.iter().map(|f| (f.one.at, f.one.yaw))
    }

    #[cfg(test)]
    pub(super) fn tell(&self, ground: &Ground) -> String {
        let most = self.pools.iter().map(|p| deep(ground, *p));
        let most = most.fold(0.0, f32::max);
        let first = self.pools.first();
        format!("{} deep spots from {first:?}, {most} m", self.pools.len())
    }

    /// On by `dt` seconds. `scares` is who comes near, and how close each may
    /// come.
    pub(super) fn step(&mut self, dt: f32, ground: &Ground, scares: &[(Vec3, f32)]) {
        for i in 0..self.fish.len() {
            let f = &self.fish[i];
            let at = f.one.at;
            let scare = scares
                .iter()
                .find(|(p, near)| (*p - at).with_y(0.0).length() < 0.6 * near)
                .map(|s| Vec2::new(s.0.x, s.0.z));
            let mut dice = f.dice;
            let bolts = scare.is_some() && f.fright <= 0.0;
            let next = (bolts || f.left < 0.0)
                .then(|| self.choose(ground, i, scare, &mut dice))
                .flatten();
            let place = next.unwrap_or(f.place);
            let mut goal = place - stream(place) * LEAD;
            if !fits(ground, goal) {
                goal = place;
            }
            let goal = Vec3::new(goal.x, self.level(ground, place, i), goal.y);
            let f = &mut self.fish[i];
            (f.dice, f.place) = (dice, place);
            f.left -= dt;
            f.fright -= dt;
            if next.is_some() {
                f.left = 7.0 + (dice >> 8) as f32 / 16_777_216.0 * 14.0;
            }
            if bolts {
                f.fright = 1.6;
            }
            let was = f.one.at;
            f.one.step(dt, goal, f.fright > 0.0);
            let down = stream(Vec2::new(at.x, at.z)) * STREAM * dt;
            f.one.at += Vec3::new(down.x, 0.0, down.y);
            let p = Vec2::new(f.one.at.x, f.one.at.z);
            let (bed, top) = (ground.at(p), ground.water(p));
            if deep(ground, p) < 0.8 * ROOM {
                // Not up the bank.
                f.one.at = was;
                f.left = f.left.min(0.4);
            } else {
                let most = (top - 0.12).max(bed + 0.12);
                f.one.at.y = f.one.at.y.clamp(bed + 0.12, most);
            }
        }
    }
}
