// SPDX-License-Identifier: MPL-2.0

//! The deer of the ravine.
//!
//! Eris lives their lives: when each one is hungry, thirsty, tired or afraid,
//! and where it goes for it. Fauna grows their bodies and moves them. This
//! file finds the meadows, the drinking places and the way between them on
//! Rainline's own ground, and carries out what Eris decided step by step.

use super::ground::river_surface;
use super::{Mesh, Vertex, World};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_eris::living::land::{Land, PlaceKind, Spot};
use foreplay_eris::living::life::{Act, HOUR, Id, Species};
use foreplay_eris::living::world::World as Life;
use foreplay_fauna::{Body, Head, Intent, Plan, Walker};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::f32::consts::{PI, TAU};

pub(super) const COAT: u32 = 77;
pub(super) const EYE: u32 = 78;
/// A day in the ravine is an hour at the screen.
const HASTE: f32 = 24.0;
/// They see somebody from here, and will not have them closer than this.
const SEES: f32 = 27.0;
const BEARS: f32 = 12.0;
/// How far ahead of its middle a drinking deer has its lips.
const REACH: f32 = 0.9;
const WALK: f32 = 1.15;
const RUN: f32 = 8.0;

const WEST: f32 = -45.0;
const NORTH: f32 = -58.0;
const WIDE: usize = 90;
const LONG: usize = 116;
/// Heights are kept every half metre, ways every metre.
const FINE: usize = 2;

/// Where hooves can go.
struct Ground {
    height: Vec<f32>,
    /// The top of the creek, or nothing.
    water: Vec<f32>,
    /// What a step onto this square metre costs, or none if it is shut.
    cost: Vec<Option<f32>>,
    /// How much stands within a few metres.
    cover: Vec<f32>,
}

fn middle(cell: usize) -> Vec2 {
    Vec2::new(
        WEST + (cell % WIDE) as f32 + 0.5,
        NORTH + (cell / WIDE) as f32 + 0.5,
    )
}

fn cell(p: Vec2) -> Option<usize> {
    let (x, z) = ((p.x - WEST).floor(), (p.y - NORTH).floor());
    (x >= 0.0 && z >= 0.0 && x < WIDE as f32 && z < LONG as f32)
        .then(|| z as usize * WIDE + x as usize)
}

/// The cells round one, with how far each is.
fn beside(at: usize) -> impl Iterator<Item = (usize, f32)> {
    let (x, z) = ((at % WIDE) as i32, (at / WIDE) as i32);
    (-1..=1)
        .flat_map(|dz| (-1..=1).map(move |dx| (dx, dz)))
        .filter_map(move |(dx, dz): (i32, i32)| {
            let (nx, nz) = (x + dx, z + dz);
            let inside = nx >= 0 && nz >= 0 && nx < WIDE as i32 && nz < LONG as i32;
            (inside && (dx, dz) != (0, 0)).then(|| {
                let far = if dx != 0 && dz != 0 { 1.414 } else { 1.0 };
                (nz as usize * WIDE + nx as usize, far)
            })
        })
}

/// Lays the triangles of a mesh over the fine grid, and calls `put` with each
/// grid point under one and the height there.
fn lay(mesh: &Mesh, which: impl Fn(&Vertex) -> bool, mut put: impl FnMut(usize, f32)) {
    let across = WIDE * FINE + 1;
    let last = Vec2::new((WIDE * FINE) as f32, (LONG * FINE) as f32);
    for t in mesh.indices.chunks_exact(3) {
        let v = [0, 1, 2].map(|k| &mesh.vertices[t[k] as usize]);
        if !v.iter().all(|v| which(v)) {
            continue;
        }
        let p = v.map(|v| Vec3::from(v.position));
        let on = |p: Vec3| Vec2::new((p.x - WEST) * FINE as f32, (p.z - NORTH) * FINE as f32);
        let [a, b, c] = p.map(on);
        let area = (b - a).perp_dot(c - a);
        if area.abs() < 1e-6 {
            continue;
        }
        let low = a.min(b).min(c).ceil().max(Vec2::ZERO);
        let high = a.max(b).max(c).floor().min(last);
        for z in low.y as i32..=high.y as i32 {
            for x in low.x as i32..=high.x as i32 {
                let q = Vec2::new(x as f32, z as f32);
                let u = (q - a).perp_dot(c - a) / area;
                let w = (b - a).perp_dot(q - a) / area;
                if u >= -0.001 && w >= -0.001 && u + w <= 1.001 {
                    let y = p[0].y + (p[1].y - p[0].y) * u + (p[2].y - p[0].y) * w;
                    put(z as usize * across + x as usize, y);
                }
            }
        }
    }
}

impl Ground {
    fn survey(world: &World) -> Self {
        let across = WIDE * FINE + 1;
        let down = LONG * FINE + 1;
        let mut height = vec![0.0; across * down];
        let workers = std::thread::available_parallelism().map_or(4, usize::from);
        std::thread::scope(|scope| {
            for (n, rows) in height
                .chunks_mut(across * down.div_ceil(workers))
                .enumerate()
            {
                scope.spawn(move || {
                    for (i, h) in rows.iter_mut().enumerate() {
                        let i = i + n * across * down.div_ceil(workers);
                        *h = super::road::ground_height(
                            WEST + (i % across) as f32 / FINE as f32,
                            NORTH + (i / across) as f32 / FINE as f32,
                        );
                    }
                });
            }
        });
        // Hooves stand on the ground that is drawn, which is coarser than the
        // measure it was cut from. The bridge, high above it, stays out.
        let mut found = vec![f32::NEG_INFINITY; height.len()];
        lay(
            &world.solid,
            |v| matches!(v.surface, 0 | 5 | 31 | 32 | 60 | 68..=70),
            |i, y| {
                if (y - height[i]).abs() < 0.6 {
                    found[i] = found[i].max(y);
                }
            },
        );
        for (h, f) in height.iter_mut().zip(found) {
            if f.is_finite() {
                *h = f;
            }
        }
        // The creek as it is drawn, without the falls.
        let mut water = vec![f32::NEG_INFINITY; height.len()];
        lay(
            &world.water,
            // Deep enough to be seen, and to drink from.
            |v| v.surface == super::water::SURFACE && v.uv[0] > 0.09,
            |i, y| {
                let z = NORTH + (i / across) as f32 / FINE as f32;
                if (y - river_surface(z)).abs() < 0.5 {
                    water[i] = water[i].max(y);
                }
            },
        );
        let mut ground = Self {
            height,
            water,
            cost: vec![Some(1.0); WIDE * LONG],
            cover: vec![0.0; WIDE * LONG],
        };
        // How high things stand on every square metre.
        let mut stands = vec![0.0f32; WIDE * LONG];
        let mesh = &world.solid;
        for t in mesh.indices.chunks_exact(3) {
            let v = [0, 1, 2].map(|k| &mesh.vertices[t[k] as usize]);
            if matches!(
                v[0].surface,
                0 | 4 | 5 | 13 | 16..=18 | 20 | 22 | 24 | 26 | 29 | 31 | 32 | 38 | 39 | 60 | 68..=70
            ) {
                continue;
            }
            let p = v.map(|v| Vec3::from(v.position));
            let long = (p[1] - p[0]).length().max((p[2] - p[0]).length());
            let n = (long / 0.4).ceil().clamp(1.0, 60.0) as usize;
            for i in 0..=n {
                for j in 0..=n - i {
                    let q = p[0]
                        + (p[1] - p[0]) * (i as f32 / n as f32)
                        + (p[2] - p[0]) * (j as f32 / n as f32);
                    let Some(c) = cell(Vec2::new(q.x, q.z)) else {
                        continue;
                    };
                    let up = q.y - ground.at(Vec2::new(q.x, q.z));
                    if up < 2.2 {
                        stands[c] = stands[c].max(up);
                    }
                }
            }
        }
        if let Some(c) = cell(Vec2::new(world.hero.root.x, world.hero.root.z)) {
            stands[c] = 2.0;
        }
        for c in 0..WIDE * LONG {
            let p = middle(c);
            let steep = ground.slope(p);
            let deep = ground.water(p) - ground.at(p);
            let edge = c % WIDE < 2 || c % WIDE > WIDE - 3 || c / WIDE < 2 || c / WIDE > LONG - 3;
            ground.cost[c] = if stands[c] > 0.42 || steep > 0.85 || deep > 0.42 || edge {
                None
            } else {
                Some(
                    1.0 + 4.0 * steep * steep
                        + if stands[c] > 0.07 { 3.0 } else { 0.0 }
                        + if deep > 0.0 { 3.0 } else { 0.0 },
                )
            };
        }
        for c in 0..WIDE * LONG {
            let (x, z) = (c % WIDE, c / WIDE);
            let mut n = 0.0;
            for dz in z.saturating_sub(4)..(z + 5).min(LONG) {
                for dx in x.saturating_sub(4)..(x + 5).min(WIDE) {
                    n += f32::from(u8::from(stands[dz * WIDE + dx] > 0.9));
                }
            }
            ground.cover[c] = n;
        }
        // Nobody squeezes past a trunk.
        let open = ground.cost.clone();
        for (c, cost) in ground.cost.iter_mut().enumerate() {
            if let Some(cost) = cost {
                *cost += beside(c).filter(|&(n, _)| open[n].is_none()).count() as f32 * 0.6;
            }
        }
        ground
    }

    fn at(&self, p: Vec2) -> f32 {
        let across = WIDE * FINE + 1;
        let x = ((p.x - WEST) * FINE as f32).clamp(0.0, (WIDE * FINE) as f32 - 0.001);
        let z = ((p.y - NORTH) * FINE as f32).clamp(0.0, (LONG * FINE) as f32 - 0.001);
        let (i, j) = (x as usize, z as usize);
        let (u, v) = (x.fract(), z.fract());
        let h = |i, j| self.height[j * across + i];
        (h(i, j) * (1.0 - u) + h(i + 1, j) * u) * (1.0 - v)
            + (h(i, j + 1) * (1.0 - u) + h(i + 1, j + 1) * u) * v
    }

    /// How high the water stands here, or minus infinity where it is dry.
    fn water(&self, p: Vec2) -> f32 {
        let x = ((p.x - WEST) * FINE as f32)
            .round()
            .clamp(0.0, (WIDE * FINE) as f32);
        let z = ((p.y - NORTH) * FINE as f32)
            .round()
            .clamp(0.0, (LONG * FINE) as f32);
        let top = self.water[z as usize * (WIDE * FINE + 1) + x as usize];
        if top > self.at(p) + 0.05 {
            top
        } else {
            f32::NEG_INFINITY
        }
    }

    fn slope(&self, p: Vec2) -> f32 {
        let d = |v: Vec2| (self.at(p + v) - self.at(p - v)) / (2.0 * v.length());
        Vec2::new(d(Vec2::X * 0.6), d(Vec2::Y * 0.6)).length()
    }

    /// The nearest open ground.
    fn open(&self, p: Vec2, fits: impl Fn(usize) -> bool) -> Option<Vec2> {
        (0..WIDE * LONG)
            .filter(|&c| self.cost[c].is_some() && fits(c))
            .map(middle)
            .min_by(|a, b| a.distance_squared(p).total_cmp(&b.distance_squared(p)))
    }

    /// Whether the straight line is as good as the way round.
    fn straight(&self, a: Vec2, b: Vec2) -> bool {
        let n = (a.distance(b) / 0.4).ceil().max(1.0) as usize;
        (0..=n).all(|i| {
            cell(a.lerp(b, i as f32 / n as f32))
                .and_then(|c| self.cost[c])
                .is_some_and(|c| c < 3.4)
        })
    }

    /// The way from here to there, keeping clear of `shy`. Empty if there is none.
    fn way(&self, from: Vec2, to: Vec2, shy: Option<Vec2>) -> Vec<Vec2> {
        let (Some(start), Some(goal)) = (
            self.open(from, |_| true).and_then(cell),
            self.open(to, |_| true).and_then(cell),
        ) else {
            return Vec::new();
        };
        let mut best = vec![(f32::MAX, usize::MAX); WIDE * LONG];
        best[start].0 = 0.0;
        let mut open = BinaryHeap::from([(Reverse(0u32), start)]);
        while let Some((_, c)) = open.pop() {
            if c == goal {
                break;
            }
            for (n, far) in beside(c) {
                let Some(cost) = self.cost[n] else { continue };
                let p = middle(n);
                let fear = shy.map_or(0.0, |s| 14.0 * (1.0 - s.distance(p) / 16.0).max(0.0));
                let all = best[c].0 + far * (cost + fear);
                if all < best[n].0 {
                    best[n] = (all, c);
                    let guess = all + p.distance(middle(goal));
                    open.push((Reverse((guess * 100.0) as u32), n));
                }
            }
        }
        if best[goal].0 == f32::MAX {
            return Vec::new();
        }
        let mut cells = vec![to];
        let mut c = goal;
        while c != start {
            cells.push(middle(c));
            c = best[c].1;
        }
        // Cut the corners that need no keeping, a few metres at a time.
        cells.reverse();
        let mut way = Vec::new();
        let mut at = from;
        let mut i = 0;
        while i < cells.len() {
            let mut k = i;
            while k + 1 < cells.len()
                && at.distance(cells[k + 1]) < 7.0
                && self.straight(at, cells[k + 1])
            {
                k += 1;
            }
            at = cells[k];
            way.push(at);
            i = k + 1;
        }
        way
    }

    /// Everything that can be walked to from the largest open piece of land.
    fn joined(&self) -> Vec<bool> {
        let mut piece = vec![0usize; WIDE * LONG];
        let mut most = (0, 0);
        for c in 0..WIDE * LONG {
            if piece[c] != 0 || self.cost[c].is_none() {
                continue;
            }
            let (name, mut todo, mut size) = (c + 1, vec![c], 0);
            piece[c] = name;
            while let Some(c) = todo.pop() {
                size += 1;
                for (n, _) in beside(c) {
                    if piece[n] == 0 && self.cost[n].is_some() {
                        piece[n] = name;
                        todo.push(n);
                    }
                }
            }
            most = most.max((size, name));
        }
        piece.iter().map(|&p| p == most.1).collect()
    }

    /// Dry ground at the edge of water shallow enough to reach into, and where
    /// the water is.
    fn bank(&self, c: usize) -> Option<Vec2> {
        let p = middle(c);
        if self.water(p) > self.at(p) || self.slope(p) > 0.5 {
            return None;
        }
        (0..16)
            .map(|k| Vec2::from_angle(k as f32 * TAU / 16.0))
            .filter(|&way| {
                let q = p + way * REACH;
                let drop = self.at(p) - self.water(q);
                self.water(q) > self.at(q) + 0.02 && drop < 0.42
            })
            .max_by(|&a, &b| {
                let deep = |w: Vec2| self.water(p + w * 1.4) - self.at(p + w * 1.4);
                deep(a).total_cmp(&deep(b))
            })
    }

    /// Finds the places Eris needs: grass, cover, a high spot and water.
    fn places(&self) -> Vec<(PlaceKind, Vec2)> {
        let joined = self.joined();
        let mut found: Vec<(PlaceKind, Vec2)> = Vec::new();
        for (kind, apart) in [
            (PlaceKind::Waterhole, 0.0),
            (PlaceKind::Waterhole, 22.0),
            (PlaceKind::Meadow, 12.0),
            (PlaceKind::Meadow, 20.0),
            (PlaceKind::Woods, 13.0),
            (PlaceKind::Woods, 16.0),
            (PlaceKind::Ridge, 13.0),
        ] {
            let score = |c: usize| {
                let p = middle(c);
                let near = found
                    .iter()
                    .map(|f| f.1.distance(p))
                    .fold(f32::MAX, f32::min);
                if near < apart || !joined[c] {
                    return f32::MIN;
                }
                // Mostly where people walk, so that they are met.
                let far = (p - Vec2::new(-4.0, 4.0)).length();
                let flat = -30.0 * self.slope(p);
                let open = |r: i32| {
                    (-r..=r)
                        .flat_map(|x| (-r..=r).map(move |z| Vec2::new(x as f32, z as f32)))
                        .filter(|&d| cell(p + d).is_some_and(|c| self.cost[c].is_some()))
                        .count() as f32
                };
                let dry = if self.water(p) > self.at(p) {
                    60.0
                } else {
                    0.0
                };
                match kind {
                    PlaceKind::Waterhole => match self.bank(c) {
                        Some(_) => open(2) - 0.6 * far + flat * 0.3,
                        None => f32::MIN,
                    },
                    PlaceKind::Meadow => open(3) - 0.5 * far + flat - dry - self.cover[c],
                    PlaceKind::Woods => {
                        0.5 * open(3) - 0.35 * far + flat - dry + self.cover[c].min(12.0) * 2.0
                    }
                    _ => 0.5 * open(3) + 2.0 * self.at(p) + flat - dry - 0.3 * far,
                }
            };
            let best = (0..WIDE * LONG)
                .filter(|&c| self.cost[c].is_some())
                .map(|c| (score(c), c))
                .max_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((s, c)) = best
                && s > f32::MIN
            {
                found.push((kind, middle(c)));
            }
        }
        found
    }
}

/// What a deer does where it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Doing {
    Going,
    Fleeing,
    Grazing,
    Drinking,
    Resting,
    Standing,
}

struct Deer {
    id: Id,
    walker: Walker,
    rest: Vec<Vec3>,
    /// What Eris last sent it to do, and where.
    order: (Act, u32),
    way: Vec<Vec2>,
    face: Option<f32>,
    doing: Doing,
    /// Seconds it has been at this, and since something frightened it.
    since: f32,
    calm: f32,
    /// Until when it keeps doing the same small thing, and which.
    beat: (f32, bool),
    dice: u32,
}

impl Deer {
    fn roll(&mut self) -> f32 {
        self.dice = self
            .dice
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        (self.dice >> 8) as f32 / 16_777_216.0
    }

    fn at(&self) -> Vec2 {
        Vec2::new(self.walker.at.x, self.walker.at.z)
    }
}

/// Turns by as much as it takes, no faster than `most`.
fn turn(yaw: f32, to: f32, most: f32) -> f32 {
    let off = (to - yaw + PI).rem_euclid(TAU) - PI;
    (off * 3.0).clamp(-most, most)
}

fn heading(way: Vec2) -> f32 {
    way.x.atan2(way.y)
}

pub(super) struct Wildlife {
    ground: Ground,
    life: Life,
    deer: Vec<Deer>,
    /// Their skins, each with its place among the bones already in it.
    pub(super) meshes: Vec<Mesh>,
    last_player: Option<Vec2>,
    pace: f32,
}

impl Wildlife {
    pub(super) fn new(world: &World) -> Result<Self, String> {
        Self::with(world, 0.007)
    }

    fn with(world: &World, fine: f32) -> Result<Self, String> {
        let ground = Ground::survey(world);
        let places = ground.places();
        if places.len() < 7 {
            return Err(format!(
                "the ravine has only {} places for deer",
                places.len()
            ));
        }
        let spots: Vec<Spot> = places
            .iter()
            .map(|&(kind, pos)| Spot {
                kind,
                name: match kind {
                    PlaceKind::Waterhole => "the creek",
                    PlaceKind::Meadow => "the clearing",
                    PlaceKind::Woods => "the timber",
                    _ => "the high ground",
                },
                pos,
                size: 4.0,
            })
            .collect();
        let mut life = Life::empty(Land::country("the ravine", &spots), 0x5EED);
        life.advance(6 * HOUR + 1200);
        let herd = [Plan::deer(3), Plan::deer(11), Plan::buck(5), Plan::deer(27)];
        let bodies: Vec<Body> = std::thread::scope(|s| {
            let all: Vec<_> = herd.iter().map(|p| s.spawn(|| p.grow(fine))).collect();
            all.into_iter()
                .map(|t| t.join().map_err(|_| "a deer did not grow".to_string()))
                .collect::<Result<_, _>>()
        })?;
        let mut deer = Vec::new();
        let mut meshes = Vec::new();
        let mut bones = 0;
        for (i, (plan, body)) in herd.iter().zip(&bodies).enumerate() {
            let home = 2 + (i / 3) as u32;
            let id = life.animal(Species::Deer, 0, home);
            // Not all of them are hungry at once.
            let b = &mut life.beings[id as usize];
            b.hunger = 0.35 + 0.1 * i as f32;
            b.thirst = 0.94 - 0.2 * i as f32;
            let at = ground
                .open(life.position(id), |_| true)
                .ok_or("no open ground for the deer")?;
            deer.push(Deer {
                id,
                walker: Walker::new(plan, Vec3::new(at.x, 0.0, at.y), i as f32 * 1.9),
                rest: body.rest.clone(),
                order: (Act::Idle, home),
                way: Vec::new(),
                face: None,
                doing: Doing::Standing,
                since: 0.0,
                calm: 60.0,
                beat: (0.0, true),
                dice: 977 * (i as u32 + 1),
            });
            meshes.push(skinned(body, bones));
            bones += body.rest.len() as u32;
        }
        Ok(Self {
            ground,
            life,
            deer,
            meshes,
            last_player: None,
            pace: 0.0,
        })
    }

    /// Bones of the whole herd.
    pub(super) fn bones(&self) -> usize {
        self.deer.iter().map(|d| d.rest.len()).sum()
    }

    /// Every bone as a turn and a shift from where it is at rest. After them, for
    /// each deer: its middle, how far it is down and which way it faces, and its
    /// four hooves.
    pub(super) fn poses(&self) -> Vec<([f32; 4], [f32; 4])> {
        let touches = self.deer.iter().flat_map(|d| {
            let w = &d.walker;
            let [a, b, c, e] = w.hooves().map(|h| h.extend(0.0).to_array());
            [
                (
                    w.at.extend(w.down()).to_array(),
                    [w.yaw.sin(), w.yaw.cos(), 0.0, 0.0],
                ),
                (a, b),
                (c, e),
            ]
        });
        self.deer
            .iter()
            .flat_map(|d| {
                let pose = d.walker.pose();
                let set = pose
                    .joints
                    .iter()
                    .zip(&d.rest)
                    .map(|(&(turn, start), &rest)| {
                        let turn: Quat = turn.normalize();
                        (
                            turn.to_array(),
                            (start - turn * rest).extend(0.0).to_array(),
                        )
                    });
                set.collect::<Vec<_>>()
            })
            .chain(touches)
            .collect()
    }

    /// Where each deer is, and what it does.
    pub(super) fn herd(&self) -> impl Iterator<Item = (Vec3, f32, Doing)> {
        self.deer
            .iter()
            .map(|d| (d.walker.at, d.walker.yaw, d.doing))
    }

    /// Lives on by `dt` seconds, with somebody's eyes at `player`.
    pub(super) fn frame(&mut self, dt: f32, player: Option<Vec3>) {
        let mut left = dt.min(0.25);
        self.life.frame(left * HASTE);
        let here = player.map(|p| Vec2::new(p.x, p.z));
        if let (Some(a), Some(b)) = (self.last_player, here)
            && dt > 0.0
        {
            let speed = (a.distance(b) / dt).min(12.0);
            self.pace += (speed - self.pace) * (1.0 - (-4.0 * dt).exp());
        }
        self.last_player = here;
        self.fears(here);
        for i in 0..self.deer.len() {
            self.obey(i, here);
        }
        while left > 1e-4 {
            let step = left.min(1.0 / 60.0);
            left -= step;
            for i in 0..self.deer.len() {
                self.step(i, step, player);
            }
        }
    }

    /// One deer that bolts takes the others near it along.
    fn fears(&mut self, player: Option<Vec2>) {
        let Some(player) = player else { return };
        let near = BEARS + 1.1 * self.pace;
        let bolts: Vec<Vec2> = self
            .deer
            .iter()
            .filter(|d| d.doing != Doing::Fleeing && d.at().distance(player) < near)
            .map(Deer::at)
            .collect();
        for i in 0..self.deer.len() {
            let d = &self.deer[i];
            let at = d.at();
            if d.doing == Doing::Fleeing || !bolts.iter().any(|b| b.distance(at) < 14.0) {
                continue;
            }
            let id = d.id;
            self.life.scare(id);
            let mut place = self.bound(id).1;
            let pos = |p: u32| self.life.land.places[p as usize].pos;
            // Not past whoever frightened it.
            let away = |p: u32| {
                let to = pos(p);
                to.distance(player) - 0.4 * to.distance(at)
                    + 9.0
                        * (to - at)
                            .normalize_or_zero()
                            .dot((at - player).normalize_or_zero())
            };
            if pos(place).distance(player) < 20.0 {
                place = (0..self.life.land.places.len() as u32)
                    .max_by(|&a, &b| away(a).total_cmp(&away(b)))
                    .unwrap_or(place);
            }
            let to = self.stand(i, place);
            let way = self.ground.way(at, to, Some(player));
            let order = self.bound(id);
            let d = &mut self.deer[i];
            (d.way, d.order, d.face) = (way, order, None);
            (d.doing, d.since, d.calm) = (Doing::Fleeing, 0.0, 0.0);
        }
    }

    /// What Eris wants it to do, and where.
    fn bound(&self, id: Id) -> (Act, u32) {
        let b = &self.life.beings[id as usize];
        b.trip
            .as_ref()
            .map_or((b.act, b.at), |t| (t.plan.act, t.plan.place))
    }

    /// Its own spot in a place, apart from the others.
    fn stand(&self, i: usize, place: u32) -> Vec2 {
        let p = &self.life.land.places[place as usize];
        let turned = Vec2::from_angle(i as f32 * 2.399 + place as f32);
        let wish = p.pos + turned * (1.2 + 0.9 * i as f32);
        let free = |c: usize| {
            let q = middle(c);
            let taken = self
                .deer
                .iter()
                .enumerate()
                .any(|(k, d)| k != i && d.way.last().map_or(d.at(), |w| *w).distance(q) < 1.9);
            !taken && (p.kind != PlaceKind::Waterhole || self.ground.bank(c).is_some())
        };
        self.ground.open(wish, free).unwrap_or(p.pos)
    }

    /// Takes a new order from Eris once the last thing is done.
    fn obey(&mut self, i: usize, player: Option<Vec2>) {
        let d = &self.deer[i];
        let order = self.bound(d.id);
        let busy = match d.doing {
            Doing::Going => true,
            Doing::Fleeing => !d.way.is_empty(),
            Doing::Standing => d.since < 3.0,
            _ => d.since < 22.0,
        };
        if busy || (order == d.order && d.doing != Doing::Fleeing && d.doing != Doing::Standing) {
            return;
        }
        let at = d.at();
        let place = &self.life.land.places[order.1 as usize];
        let far = at.distance(place.pos);
        if order.1 != d.order.1 || far > 9.0 {
            let to = self.stand(i, order.1);
            // It does not walk up to somebody.
            if player.is_some_and(|p| p.distance(to) < 15.0) {
                self.deer[i].doing = Doing::Standing;
                self.deer[i].since = 0.0;
                return;
            }
            let way = self.ground.way(at, to, player);
            let d = &mut self.deer[i];
            (d.doing, d.since, d.order, d.way, d.face) = (Doing::Going, 0.0, order, way, None);
            return;
        }
        let bank = cell(at).and_then(|c| self.ground.bank(c));
        let d = &mut self.deer[i];
        let doing = match order.0 {
            Act::Drink if bank.is_some() => Doing::Drinking,
            Act::Graze => Doing::Grazing,
            Act::Rest if d.calm > 14.0 => Doing::Resting,
            _ => Doing::Standing,
        };
        if doing != d.doing || order != d.order {
            (d.doing, d.since, d.beat) = (doing, 0.0, (0.0, true));
        }
        d.order = order;
        d.face = bank.filter(|_| doing == Doing::Drinking).map(heading);
    }

    fn step(&mut self, i: usize, dt: f32, player: Option<Vec3>) {
        let others: Vec<Vec2> = (0..self.deer.len())
            .filter(|&k| k != i)
            .map(|k| self.deer[k].at())
            .collect();
        let ground = &self.ground;
        let d = &mut self.deer[i];
        d.since += dt;
        d.calm += dt;
        let at = d.at();
        let yaw = d.walker.yaw;
        let ahead = Vec2::new(yaw.sin(), yaw.cos());
        let mut want = Intent::STAND;
        want.alarm = (1.0 - (d.calm - 4.0) / 9.0).clamp(0.0, 1.0);
        let runs = d.doing == Doing::Fleeing;
        while d
            .way
            .first()
            .is_some_and(|w| w.distance(at) < if runs { 1.3 } else { 0.45 })
        {
            d.way.remove(0);
        }
        let seen = player.filter(|p| p.distance(d.walker.at) < SEES);
        if let Some(&next) = d.way.first() {
            let most = if runs { 3.2 } else { 1.5 };
            let mut to = next - at;
            // Round each other, not through.
            for o in &others {
                let off = at - *o;
                if off.length() < 1.5 && off.dot(ahead) < 0.2 {
                    to += off.perp().normalize_or_zero() * 0.8 + off * 0.4;
                }
            }
            let to = heading(to);
            want.turn = turn(yaw, to, most);
            let on = (to - yaw).cos().max(0.0);
            let far: f32 =
                at.distance(next) + d.way.windows(2).map(|w| w[0].distance(w[1])).sum::<f32>();
            // Slower round corners, and up steep ground.
            let corner = d.way.get(1).map_or(1.0, |&n| {
                let turned = (n - next)
                    .normalize_or_zero()
                    .dot((next - at).normalize_or_zero());
                (0.55 + 0.45 * turned + at.distance(next) / 8.0).clamp(0.4, 1.0)
            });
            want.speed = if runs {
                (RUN * corner).min(1.0 + (2.0 * 2.6 * far).sqrt()) * on
            } else {
                WALK.min(0.35 + far) * on * on
            };
            if !runs {
                want.head = Head::Easy;
            }
        } else {
            if matches!(d.doing, Doing::Going) {
                (d.doing, d.since) = (Doing::Standing, 3.0);
            } else if runs && d.since > 1.0 {
                (d.doing, d.since) = (Doing::Standing, 0.0);
            }
            if d.since >= d.beat.0 {
                let down = !d.beat.1;
                let long = if down {
                    7.0 + 9.0 * d.roll()
                } else {
                    1.8 + 2.6 * d.roll()
                };
                d.beat = (d.since + long, down);
                // A few steps on to the next mouthful.
                if down && d.doing == Doing::Grazing {
                    let to = at + Vec2::from_angle(d.roll() * TAU) * 0.6 + ahead * 0.9;
                    let ok = ground.straight(at, to) && others.iter().all(|o| o.distance(to) > 1.8);
                    if ok {
                        d.way.push(to);
                    }
                }
            }
            if let Some(to) = d.face {
                want.turn = turn(yaw, to, 0.9);
            }
            let facing = d.face.is_none_or(|to| (to - yaw).cos() > 0.97);
            let there = d.doing != Doing::Drinking || ground.water(at + ahead * 0.55).is_finite();
            if !there && facing {
                // The last steps down to the water.
                want.speed = 0.4;
            } else if matches!(d.doing, Doing::Grazing | Doing::Drinking) && d.beat.1 && facing {
                want.head = Head::Ground;
            }
        }
        if let Some(p) = seen
            && !runs
        {
            // It stops what it does and watches.
            let near = 1.0 - (p.distance(d.walker.at) - BEARS) / (SEES - BEARS);
            let long = 5.0 + 9.0 * near;
            if (d.since + d.id as f32 * 1.7).rem_euclid(long + 5.0) < long {
                want.head = Head::Look(p);
                want.alarm = want.alarm.max(0.25 + 0.4 * near);
                want.speed *= 0.3;
            }
        }
        d.walker.rest(d.doing == Doing::Resting);
        let drinks = d.doing == Doing::Drinking;
        d.walker.step(dt, &want, |p| {
            let h = ground.at(p);
            // Its lips stop at the water, its hooves do not.
            if drinks && (p - at).dot(ahead) > 0.62 {
                h.max(ground.water(p))
            } else {
                h
            }
        });
    }
}

/// The skin of one animal for Rainline's shader: four bones in one number,
/// their weights in the other.
fn skinned(body: &Body, first: u32) -> Mesh {
    let mut vertices: Vec<Vertex> = body
        .vertices
        .iter()
        .map(|v| {
            let mut out = Vertex::new(v.pos, v.normal, v.colour.to_array(), COAT);
            out.uv = [v.rough, v.hair];
            out.hinge = v.grain.to_array();
            out.hinge_axis = first;
            out.skin = [
                u32::from_le_bytes(v.bones),
                u32::from_le_bytes(v.weights.map(|w| (w * 255.0).round() as u8)),
            ];
            out
        })
        .collect();
    for eye in &body.eyes {
        for &i in &body.indices[eye.indices.clone()] {
            vertices[i as usize].surface = EYE;
        }
    }
    Mesh {
        vertices,
        indices: body.indices.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deer_live_in_the_ravine_and_run_from_people() {
        let world = World::build().unwrap();
        let mut wild = Wildlife::with(&world, 0.05).unwrap();
        let mut seen = std::collections::HashSet::new();
        for _ in 0..(20 * 60 * 10) {
            let before: Vec<Vec2> = wild.deer.iter().map(Deer::at).collect();
            wild.frame(0.1, None);
            for (d, was) in wild.deer.iter().zip(before) {
                assert!(d.at().distance(was) < 0.9, "a deer jumped");
                seen.insert(format!("{:?}", d.doing));
                let c = cell(d.at()).expect("a deer left the map");
                let deep = wild.ground.water(d.at()) - wild.ground.at(d.at());
                assert!(deep < 0.7, "a deer in {deep} m of water at {:?}", middle(c));
            }
        }
        for what in ["Going", "Grazing", "Drinking", "Resting"] {
            assert!(seen.contains(what), "no deer was ever {what}: {seen:?}");
        }
        // Somebody walks up to one: it lets them come, watches, and is gone.
        let at = wild.deer[0].at();
        let from = at + Vec2::new(18.0, 0.0);
        let mut ran = false;
        for k in 0..400 {
            let p = from.move_towards(at, k as f32 * 0.14);
            wild.frame(0.1, Some(Vec3::new(p.x, wild.ground.at(p) + 1.7, p.y)));
            ran |= wild.deer[0].doing == Doing::Fleeing;
        }
        assert!(ran);
        assert!(wild.deer[0].at().distance(at) > 9.0);
    }
}
