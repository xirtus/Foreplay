// SPDX-License-Identifier: MPL-2.0
//! Somebody who knows the way: from the pavement down to the train, along the line and up to the
//! street at the other end. It proves that the level can be played through, and films it.

use crate::play::{Game, Spot, TICK};
use crate::ride::CARS;
use bevy_math::Vec3;

/// What the guide is about to do.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Do {
    /// Walk to a place in a neighbourhood's axes.
    Go(usize, Vec3),
    /// Wait for a train on the track that leaves station `k` and get in.
    Board(usize),
    /// Stand in the car, looking out, until it stops at the station.
    Ride(usize),
    /// Out of the nearest door, to the wall side of the platform.
    Leave(usize),
    End,
}

#[derive(Clone, Debug)]
pub struct Tour {
    list: Vec<Do>,
    at: usize,
    /// Seconds spent on this item.
    pub since: f32,
    door: usize,
    inside: bool,
    /// Seconds without getting on, and of a step to the side.
    held: f32,
    aside: f32,
}

impl Tour {
    /// From the first station to the second.
    #[must_use]
    pub fn new(g: &Game) -> Self {
        let (a, b) = (g.town.station(0).clone(), g.town.station(1).clone());
        let way = |s: &crate::station::StationSpec| {
            let st = s.stairs();
            let z = (st.near + st.far) as f32 * 0.5 + 0.02;
            let y = s.platform as f32;
            // through the middle turnstile
            let (z0, lane) = (st.near as f32 - 0.65 + 0.12, ((s.wall() - st.near + 0.65 - 0.24) / 3.0) as f32);
            let gate = st.foot as f32 - 4.2;
            [Vec3::new(st.top() as f32 + 1.6, s.street as f32, z), Vec3::new(st.foot as f32 - 1.0, y, z), Vec3::new(gate + 1.7, y, z0 + lane * 1.5), Vec3::new(gate - 0.9, y, z0 + lane * 1.5)]
        };
        let (d, u) = (way(&a), way(&b));
        let edge = Vec3::new(2.0, a.platform as f32, a.edge() as f32 + 1.1);
        let mut list: Vec<Do> = d.iter().map(|p| Do::Go(0, *p)).collect();
        list.extend([Do::Go(0, edge), Do::Board(0), Do::Ride(1), Do::Leave(1)]);
        list.extend(u.iter().rev().map(|p| Do::Go(1, *p)));
        list.push(Do::Go(1, u[0] + Vec3::new(6.0, 0.0, -0.6)));
        list.push(Do::End);
        Self { list, at: 0, since: 0.0, door: 0, inside: false, held: 0.0, aside: 0.0 }
    }

    #[must_use]
    pub fn done(&self) -> bool {
        self.list[self.at] == Do::End
    }

    /// What is going on, for whoever reads along.
    #[must_use]
    pub fn now(&self) -> String {
        format!("{:?}", self.list[self.at])
    }

    /// The car and the middle of its door nearest to the walker on the open side, in the world:
    /// a point inside, one in the doorway and one outside.
    fn door(&mut self, g: &Game, pick: bool) -> [Vec3; 3] {
        let cars = &g.town.trains.cars.cars;
        let spots = |k: usize| {
            let c = &cars[k / 8];
            let d = &c.plan.doors[k % 8];
            let m = (d.lo + d.hi) * 0.5;
            let at = |x: f32| c.at.transform_point3(Vec3::new(x, c.plan.floor, m.y));
            [at(0.0), at(m.x), at(m.x * 1.75)]
        };
        if pick {
            // right-hand doors are the last four of each car
            let own = (0..CARS * 8).filter(|k| k % 8 >= 4);
            let near = |k: &usize| spots(*k)[1].distance(g.who.pos);
            self.door = own.min_by(|a, b| near(a).total_cmp(&near(b))).unwrap_or(4);
        }
        spots(self.door)
    }

    /// One step of the game.
    pub fn step(&mut self, g: &mut Game) {
        self.since += TICK;
        let next = match self.list[self.at] {
            Do::Go(k, p) => {
                let p = g.town.place(k, p);
                let way = (p - g.who.pos).with_y(0.0).normalize_or_zero();
                if self.aside > 0.0 {
                    // round whatever stands there, on the left
                    self.aside -= TICK;
                    let to = g.who.pos + Vec3::Y.cross(way) * 1.0 + way * 0.3;
                    g.walk_to(to, Some(p + Vec3::Y * 1.6), false);
                } else {
                    let was = g.who.pos;
                    let there = g.walk_to(p, None, false);
                    self.held = if (g.who.pos - was).dot(way) < 0.3 * TICK { self.held + TICK } else { 0.0 };
                    if there {
                        self.held = 0.0;
                    }
                    if self.held > 0.7 {
                        (self.held, self.aside) = (0.0, 0.7);
                    }
                    if there { self.at += 1; self.since = 0.0; }
                }
                false
            }
            Do::Board(k) => {
                let run = &g.town.trains.trains[0].run;
                let here = run.wait.is_some_and(|t| t > 6.0) && run.next % 2 == k && run.doors[1] > 0.95;
                if self.inside || here {
                    let d = self.door(g, !self.inside);
                    self.inside = true;
                    // first in front of the door, then through it
                    let aboard = matches!(g.spot, Spot::Train(_));
                    let me = g.who.pos;
                    let flat = |a: Vec3| (a - me).with_y(0.0).length();
                    let line = (d[2] - d[0]).with_y(0.0).normalize();
                    let off = ((g.who.pos - d[0]).with_y(0.0) - line * (g.who.pos - d[0]).with_y(0.0).dot(line)).length();
                    let to = if !aboard && off > 0.2 && flat(d[1]) > 0.3 { d[2] } else { d[0] };
                    g.walk_to(to, None, false) && aboard && flat(d[0]) < 0.3
                } else {
                    // looks down the track the train comes from
                    let p = g.who.pos;
                    let from = g.town.trains.cars.cars[0].at.translation;
                    let to = if run.wait.is_none() && Vec3::from(from).distance(p) < 120.0 { Vec3::from(from) + Vec3::Y * 2.0 } else { g.town.place(k, Vec3::new(-30.0, 2.0, 2.0)) };
                    g.walk_to(p, Some(to), false);
                    false
                }
            }
            Do::Ride(k) => {
                let c = g.town.trains.cars.cars[self.door / 8].at;
                let t = self.since;
                // along the car first, then out of the window
                let look = if t < 7.0 || t % 40.0 > 28.0 { Vec3::new(0.3, 2.3, 30.0) } else { Vec3::new(-3.5, 2.5, 4.0) };
                let p = g.who.pos;
                g.walk_to(p, Some(c.transform_point3(look)), false);
                let run = &g.town.trains.trains[0].run;
                run.next % 2 == k && run.wait.is_some() && run.doors[1] > 0.95
            }
            Do::Leave(_) => {
                let d = self.door(g, false);
                g.walk_to(d[2], None, false) && !matches!(g.spot, Spot::Train(_))
            }
            Do::End => {
                let p = g.who.pos;
                g.walk_to(p, None, false);
                false
            }
        };
        if next {
            self.at += 1;
            self.since = 0.0;
        }
    }
}
