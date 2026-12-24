// SPDX-License-Identifier: MPL-2.0

//! A great horned owl and three crows in the ravine.
//!
//! Eris decides when each of them is tired or hungry and where it goes for it,
//! as it does for the herd. This file finds branches to sit on, lays their way
//! through the air clear of the trees, and lets them come down on it. The owl
//! sleeps on a branch by day and drops on mice from it at night; the crows go
//! about on the ground, come to what lies dead, and roost.

use super::wildlife::{Ground, cell};
use super::{Vertex, World};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_eris::living::life::{Act, Id, Species};
use foreplay_eris::living::world::World as Life;
use foreplay_fauna::wing::Flight;
use foreplay_fauna::{Body, Pose, crow, owl};
use std::collections::HashMap;
use std::f32::consts::TAU;

/// The wood that does not sway.
const BARK: u32 = 3;
const CROWS: usize = 3;
/// The air is kept in cubes of a metre, this high over [`FLOOR`].
const HIGH: usize = 44;
const FLOOR: f32 = -6.0;

/// A place on a branch: the top of it, and which way it runs.
#[derive(Clone, Copy, Debug)]
pub(super) struct Perch {
    pub at: Vec3,
    pub run: Vec2,
}

/// What stands in the way of wings.
struct Air {
    wide: usize,
    full: Vec<u8>,
    low: Vec2,
}

impl Air {
    fn survey(world: &World, ground: &Ground, [low, high]: [Vec2; 2]) -> Self {
        let size = (high - low).ceil();
        let wide = size.x as usize;
        let mut air = Self {
            wide,
            full: vec![0; wide * size.y as usize * HIGH],
            low,
        };
        let hero = &world.hero.flora.vertices;
        for v in world.solid.vertices.iter().chain(hero) {
            let p = Vec3::from(v.position);
            if p.y > ground.at(Vec2::new(p.x, p.z)) + 0.8
                && let Some(i) = air.index(p)
            {
                // Leaves give way, wood does not.
                let hard = if matches!(v.surface, 4 | 29 | 30) {
                    1
                } else {
                    4
                };
                air.full[i] = air.full[i].max(hard);
            }
        }
        air
    }

    fn index(&self, p: Vec3) -> Option<usize> {
        let q = p - Vec3::new(self.low.x, FLOOR, self.low.y);
        let long = self.full.len() / (self.wide * HIGH);
        let inside = q.min_element() >= 0.0
            && q.x < self.wide as f32
            && q.y < HIGH as f32
            && q.z < long as f32;
        inside.then(|| (q.y as usize * long + q.z as usize) * self.wide + q.x as usize)
    }

    fn at(&self, p: Vec3) -> f32 {
        self.index(p).map_or(0.0, |i| f32::from(self.full[i]))
    }
}

/// A way through the air.
#[derive(Clone, Copy, Debug)]
struct Way {
    points: [Vec3; 4],
    long: f32,
    /// How much of it is behind, 0 to 1, and for how many seconds.
    gone: f32,
    since: f32,
}

impl Way {
    fn at(&self, t: f32) -> Vec3 {
        let [a, b, c, d] = self.points;
        let s = 1.0 - t;
        a * s * s * s + b * 3.0 * s * s * t + c * 3.0 * s * t * t + d * t * t * t
    }

    fn slope(&self, t: f32) -> Vec3 {
        let [a, b, c, d] = self.points;
        let s = 1.0 - t;
        ((b - a) * s * s + (c - b) * 2.0 * s * t + (d - c) * t * t) * 3.0
    }

    /// The clearest of some ways from `a`, looking along `from`, to `b`, where
    /// it comes in along one of `into`.
    fn find(air: &Air, ground: &Ground, a: Vec3, from: Vec2, b: Vec3, into: &[Vec2]) -> Self {
        let flat = |v: Vec2| Vec3::new(v.x, 0.0, v.y);
        let far = a.distance(b);
        let across = flat(Vec2::new(b.x - a.x, b.z - a.z).perp().normalize_or(Vec2::X));
        let mut best = (f32::MAX, None);
        for &face in into {
            for up in [0.0f32, 2.0, 5.0, 9.0, 15.0, 22.0] {
                for side in [0.0f32, 4.0, -4.0, 9.0, -9.0] {
                    let lift = Vec3::Y * up + across * side;
                    let points = [
                        a,
                        a + flat(from) * far.min(24.0) * 0.28 + lift,
                        b - flat(face) * far.min(24.0) * 0.28 + lift + Vec3::Y * 0.6,
                        b,
                    ];
                    let mut way = Self {
                        points,
                        long: 0.0,
                        gone: 0.0,
                        since: 0.0,
                    };
                    let steps = 48;
                    let mut cost = 0.04 * up + 0.05 * side.abs();
                    let mut was = a;
                    for i in 1..=steps {
                        let p = way.at(i as f32 / steps as f32);
                        way.long += p.distance(was);
                        was = p;
                        let ends = p.distance(a).min(p.distance(b));
                        if ends > 1.3 {
                            cost += air.at(p);
                            let over = p.y - ground.at(Vec2::new(p.x, p.z));
                            cost += 8.0 * (0.8 - over).max(0.0);
                        }
                    }
                    cost += 0.03 * way.long;
                    if cost < best.0 {
                        best = (cost, Some(way));
                    }
                }
            }
        }
        best.1.unwrap_or(Self {
            points: [a, a, b, b],
            long: far.max(0.1),
            gone: 0.0,
            since: 0.0,
        })
    }
}

/// Branches that a bird of this size can sit on, the best first, and apart.
fn perches(world: &World, ground: &Ground) -> Vec<Perch> {
    const SPAN: f32 = 0.5;
    let key = |p: Vec3| (p / SPAN).floor().as_ivec3();
    let mesh = &world.solid;
    let up = |p: Vec3| p.y - ground.at(Vec2::new(p.x, p.z));
    let mut wood: HashMap<_, Vec<Vec3>> = HashMap::new();
    let mut leaves: HashMap<_, u32> = HashMap::new();
    for v in &mesh.vertices {
        let p = Vec3::from(v.position);
        if !(2.0..18.0).contains(&up(p)) {
            continue;
        }
        match v.surface {
            BARK => wood.entry(key(p)).or_default().push(p),
            4 | 29 => *leaves.entry(key(p)).or_default() += 1,
            _ => {}
        }
    }
    let near = |p: Vec3, r: f32| {
        let (a, b) = (key(p - Vec3::splat(r)), key(p + Vec3::splat(r)));
        let mut all = Vec::new();
        for x in a.x..=b.x {
            for y in a.y..=b.y {
                for z in a.z..=b.z {
                    if let Some(some) = wood.get(&bevy_math::IVec3::new(x, y, z)) {
                        all.extend(some.iter().filter(|q| q.distance(p) < r));
                    }
                }
            }
        }
        all
    };
    let mut found: Vec<(f32, Perch)> = Vec::new();
    for t in mesh.indices.chunks_exact(3) {
        let v: [&Vertex; 3] = [0, 1, 2].map(|k| &mesh.vertices[t[k] as usize]);
        if v[0].surface != BARK || v.iter().any(|v| v.normal[1] < 0.55) {
            continue;
        }
        let p = v.iter().map(|v| Vec3::from(v.position)).sum::<Vec3>() / 3.0;
        let high = up(p);
        if !(3.0..15.0).contains(&high) || cell(Vec2::new(p.x, p.z)).is_none() {
            continue;
        }
        let round = near(p, 0.55);
        if round.len() < 8 {
            continue;
        }
        // The line of the branch, and how thick it is.
        let mid = round.iter().sum::<Vec3>() / round.len() as f32;
        let mut run = Vec3::new(0.7, 0.1, 0.7);
        for _ in 0..12 {
            let next: Vec3 = round.iter().map(|q| (*q - mid) * (*q - mid).dot(run)).sum();
            run = next.normalize_or(run);
        }
        let off = |q: Vec3| (q - mid).reject_from_normalized(run).length();
        let thick = round.iter().map(|q| off(*q)).sum::<f32>() / round.len() as f32;
        let most = round.iter().map(|q| off(*q)).fold(0.0, f32::max);
        if run.y.abs() > 0.30 || !(0.018..0.10).contains(&thick) || most > 2.0 * thick {
            continue;
        }
        // On the ridge of it.
        let along = (p - mid).dot(run);
        let at = mid + run * along + Vec3::Y * thick / (1.0 - run.y * run.y).sqrt();
        let body = near(at + Vec3::Y * 0.36, 0.27);
        if !body.is_empty() {
            continue;
        }
        let shade = leaves.get(&key(at + Vec3::Y * 0.3)).copied().unwrap_or(0);
        let score = 0.25 * (high - 4.5).abs() + 0.02 * shade as f32 + 14.0 * (thick - 0.05).abs();
        found.push((
            score,
            Perch {
                at,
                run: Vec2::new(run.x, run.z).normalize_or(Vec2::X),
            },
        ));
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut best: Vec<Perch> = Vec::new();
    for (_, p) in found {
        if best.iter().all(|b| b.at.distance(p.at) > 5.0) {
            best.push(p);
        }
        if best.len() == 14 {
            break;
        }
    }
    best
}

/// Its body while it is not in the air.
enum Rest {
    Owl(owl::Watch),
    Crow(crow::Walk),
}

/// Where it is, or where it will come down.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Seat {
    Branch(usize),
    Ground(Vec2),
}

struct Bird {
    id: Id,
    rest: Rest,
    flight: Flight,
    /// Its way through the air, if it is up.
    way: Option<Way>,
    seat: Seat,
    /// Which way it will look when it is down.
    face: f32,
    order: (Act, u32),
    /// Seconds until it thinks of something else.
    left: f32,
    dice: u32,
}

impl Bird {
    fn roll(&mut self) -> f32 {
        self.dice = self
            .dice
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        (self.dice >> 8) as f32 / 16_777_216.0
    }

    fn at(&self) -> Vec3 {
        match (&self.way, &self.rest) {
            (Some(_), _) => self.flight.at,
            (None, Rest::Owl(w)) => w.at,
            (None, Rest::Crow(w)) => w.at,
        }
    }

    /// From its soles to its middle.
    fn tall(&self) -> f32 {
        match self.rest {
            Rest::Owl(_) => 0.21,
            Rest::Crow(_) => 0.15,
        }
    }

    fn yaw(&self) -> f32 {
        match (&self.way, &self.rest) {
            (Some(_), _) => self.flight.yaw,
            (None, Rest::Owl(w)) => w.yaw,
            (None, Rest::Crow(w)) => w.yaw,
        }
    }
}

pub(super) struct Flock {
    birds: Vec<Bird>,
    perches: Vec<Perch>,
    air: Air,
    /// Rest places of the bones of the owl that sits and that flies, and of the
    /// crow's.
    bones: [Vec<Vec3>; 4],
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Flock {
    /// Everybody on a branch of their own. None where there are too few.
    pub(super) fn new(world: &World, ground: &Ground, bounds: [Vec2; 2], life: &mut Life) -> Self {
        let perches = perches(world, ground);
        let mut birds = Vec::new();
        for i in 0..(1 + CROWS).min(perches.len()) {
            let perch = perches[i];
            let face = perch.run.perp();
            let yaw = face.x.atan2(face.y);
            let kind = if i == 0 { Species::Owl } else { Species::Crow };
            let home = nearest(life, perch.at);
            let id = life.animal(kind, 0, home);
            life.beings[id as usize].hunger = 0.55;
            let time = 3.7 * i as f32;

            birds.push(Bird {
                id,
                rest: if i == 0 {
                    Rest::Owl(owl::Watch::new(perch.at, yaw, time))
                } else {
                    Rest::Crow(crow::Walk::new(perch.at, yaw, time))
                },
                flight: if i == 0 {
                    owl::flight(perch.at, yaw, time)
                } else {
                    crow::flight(perch.at, yaw, time)
                },
                way: None,
                seat: Seat::Branch(i),
                face: yaw,
                order: (Act::Idle, home),
                left: 6.0 + time,
                dice: 7919 * (i as u32 + 1),
            });
        }
        Self {
            birds,
            perches,
            air: Air::survey(world, ground, bounds),
            bones: [const { Vec::new() }; 4],
        }
    }

    /// The bodies: an owl that sits and one that flies, a crow that stands and
    /// one that flies.
    pub(super) fn grow() -> Vec<Body> {
        std::thread::scope(|s| {
            let all = [owl::sit, owl::grow, crow::stand, crow::grow].map(|f| s.spawn(f));
            all.into_iter()
                .map(|t| t.join().unwrap_or_default())
                .collect()
        })
    }

    /// Everything that is drawn: two bodies for each, one of them out of sight.
    pub(super) fn bodies<'a>(&'a mut self, grown: &'a [Body]) -> impl Iterator<Item = &'a Body> {
        for (rest, body) in self.bones.iter_mut().zip(grown) {
            rest.clone_from(&body.rest);
        }
        self.birds
            .iter()
            .flat_map(move |b| grown.iter().skip(Self::first(b)).take(2))
    }

    fn first(bird: &Bird) -> usize {
        match bird.rest {
            Rest::Owl(_) => 0,
            Rest::Crow(_) => 2,
        }
    }

    pub(super) fn bones(&self) -> usize {
        let of = |b: &Bird| {
            let k = Self::first(b);
            self.bones[k].len() + self.bones[k + 1].len()
        };
        self.birds.iter().map(of).sum()
    }

    /// Every bone as a turn and a shift from where it is at rest.
    pub(super) fn poses(&self) -> impl Iterator<Item = ([f32; 4], [f32; 4])> {
        self.birds.iter().flat_map(move |b| {
            let sits = match &b.rest {
                Rest::Owl(w) => w.pose(),
                Rest::Crow(w) => w.pose(),
            };
            let flies = b.way.is_some();
            let k = Self::first(b);
            let two = [(sits, !flies, k), (b.flight.pose(), flies, k + 1)];
            two.into_iter().flat_map(move |(pose, seen, k)| {
                let Pose { joints, .. } = pose;
                let down = Vec3::Y * if seen { 0.0 } else { -500.0 };
                joints.into_iter().zip(&self.bones[k]).map(
                    move |((turn, start), &rest): ((Quat, Vec3), _)| {
                        let shift = start - turn * rest + down;
                        (turn.to_array(), shift.extend(0.0).to_array())
                    },
                )
            })
        })
    }

    /// Who is where, which way it looks, and whether it is in the air.
    pub(super) fn birds(&self) -> impl Iterator<Item = (Species, Vec3, f32, bool, bool)> {
        self.birds.iter().map(|b| {
            let kind = match b.rest {
                Rest::Owl(_) => Species::Owl,
                Rest::Crow(_) => Species::Crow,
            };
            let branch = matches!(b.seat, Seat::Branch(_));
            (kind, b.at(), b.yaw(), b.way.is_some(), branch)
        })
    }

    #[cfg(test)]
    pub(super) fn tell(&self) -> String {
        format!("branches: {:.1?}", self.perches)
    }

    /// How much stands between two points, for pictures.
    pub(super) fn hidden(&self, a: Vec3, b: Vec3) -> f32 {
        let n = (a.distance(b) / 0.2).ceil().max(1.0) as usize;
        let on = (0..n).map(|k| a.lerp(b, k as f32 / n as f32));
        on.filter(|p| p.distance(b) > 0.6)
            .map(|p| self.air.at(p))
            .sum()
    }

    /// Off to a seat.

    fn go(&mut self, i: usize, seat: Seat, ground: &Ground) {
        let b = &self.birds[i];
        let tall = b.tall();
        let start = if b.way.is_some() {
            b.flight.at
        } else {
            b.at() + Vec3::Y * tall
        };
        let from = Vec2::new(b.yaw().sin(), b.yaw().cos());
        let (to, into) = match seat {
            Seat::Branch(k) => {
                let p = self.perches[k];
                (p.at, vec![p.run.perp(), -p.run.perp()])
            }
            Seat::Ground(p) => {
                let ahead = (p - Vec2::new(start.x, start.z)).normalize_or(from);
                let turned = [0.0f32, 0.9, -0.9].map(|a| Vec2::from_angle(a).rotate(ahead));
                (Vec3::new(p.x, ground.at(p), p.y), turned.to_vec())
            }
        };
        let end = to + Vec3::Y * tall;
        let way = Way::find(&self.air, ground, start, from, end, &into);
        let last = way.slope(1.0);
        // Straight across the branch.
        let last = Vec2::new(last.x, last.z).normalize_or(into[0]);
        let face = into
            .iter()
            .copied()
            .max_by(|a, b| a.dot(last).total_cmp(&b.dot(last)))
            .unwrap_or(last);
        let b = &mut self.birds[i];
        if b.way.is_none() {
            b.flight.at = start;
            b.flight.yaw = b.yaw();
            (b.flight.bank, b.flight.pitch, b.flight.beat) = (0.0, 0.0, 1.0);
        }
        (b.way, b.seat, b.face) = (Some(way), seat, face.x.atan2(face.y));
    }

    /// The free branch that suits best: near `near`, and far from who scares it.
    fn branch(&self, i: usize, near: Vec2, scare: Option<Vec3>) -> Option<Seat> {
        let owl = matches!(self.birds[i].rest, Rest::Owl(_));
        let cost = |k: usize| {
            let p = self.perches[k].at;
            let fear = scare.map_or(0.0, |s| 60.0 * smooth(26.0, 8.0, s.distance(p)));
            Vec2::new(p.x, p.z).distance(near) + fear
        };
        (0..self.perches.len())
            .filter(|&k| {
                self.birds.iter().enumerate().all(|(n, b)| {
                    let other = matches!(b.rest, Rest::Owl(_));
                    let apart = if other == owl { 0.0 } else { 6.0 };
                    let taken =
                        b.seat == Seat::Branch(k) || b.at().distance(self.perches[k].at) < apart;
                    n == i || !taken
                })
            })
            .min_by(|&a, &b| cost(a).total_cmp(&cost(b)))
            .map(Seat::Branch)
    }

    /// Open ground near a place, apart from the others.
    fn spot(&self, i: usize, near: Vec2, ground: &Ground) -> Option<Seat> {
        let free = |p: Vec2| {
            ground.dry(p)
                && ground.slope(p) < 0.35
                && self.birds.iter().enumerate().all(|(n, b)| {
                    let q = match b.seat {
                        Seat::Ground(q) if b.way.is_some() => q,
                        _ => Vec2::new(b.at().x, b.at().z),
                    };
                    n == i || q.distance(p) > 0.8
                })
        };
        ground.open_at(near, free).map(Seat::Ground)
    }

    /// On by `dt` seconds. `scares` is who comes near on the ground, the
    /// player's eyes first, and how close each may come.
    pub(super) fn step(
        &mut self,
        dt: f32,
        life: &mut Life,
        ground: &Ground,
        scares: &[(Vec3, f32)],
        meat: &[(Id, Vec2)],
    ) {
        for i in 0..self.birds.len() {
            if self.birds[i].way.is_some() {
                self.fly(i, dt, ground);
            } else {
                self.sit(i, dt, ground);
            }
            let at = self.birds[i].at();
            let scare = scares
                .iter()
                .find(|(p, near)| p.distance(at) < *near)
                .map(|s| s.0);
            if self.birds[i].way.is_some() {
                continue;
            }
            if let Some(s) = scare {
                let away = Vec2::new(at.x - s.x, at.z - s.z).normalize_or(Vec2::X) * 12.0;
                if let Some(seat) = self.branch(i, Vec2::new(at.x, at.z) + away, scare)
                    && seat != self.birds[i].seat
                {
                    self.go(i, seat, ground);
                    self.birds[i].left = 14.0;
                }
                continue;
            }
            self.birds[i].left -= dt;
            if self.birds[i].left < 0.0 {
                self.think(i, life, ground, scares, meat);
            }
        }
    }

    fn fly(&mut self, i: usize, dt: f32, ground: &Ground) {
        let b = &mut self.birds[i];
        let Some(way) = &mut b.way else { return };
        way.since += dt;
        let (done, rest) = (way.long * way.gone, way.long * (1.0 - way.gone));
        let speed = b
            .flight
            .manner
            .speed
            .min(1.8 + (10.0 * done).sqrt())
            .min(1.4 + (7.0 * rest).sqrt());
        let slope = way.slope(way.gone);
        // Never stuck where the way folds.
        way.gone += speed * dt / slope.length().max(0.25 * way.long).max(0.05);
        if way.gone < 1.0 {
            let up = smooth(0.40, 0.0, way.since);
            let down = smooth(1.3, 0.05, rest);
            let waves = b.flight.manner.waves;
            let glides =
                waves > 0.0 && (way.since / waves).fract() > 0.42 && slope.y < 0.5 && rest > 6.0;
            let work = if glides { 0.0 } else { 1.0 };
            let at = way.at(way.gone);
            b.flight.carry(dt, at, work, up.max(down));
            return;
        }
        let at = match b.seat {
            Seat::Branch(k) => self.perches[k].at,
            Seat::Ground(p) => Vec3::new(p.x, ground.at(p), p.y),
        };
        b.way = None;
        let yaw = match b.seat {
            Seat::Branch(_) => b.face,
            Seat::Ground(_) => b.flight.yaw,
        };
        match &mut b.rest {
            Rest::Owl(w) => (w.at, w.yaw, w.look) = (at, yaw, Vec3::ZERO),
            Rest::Crow(w) => {
                (w.at, w.yaw, w.look, w.speed) = (at, yaw, Vec2::ZERO, 0.0);
                (w.goal, w.mark) = (None, None);
            }
        }
    }

    fn sit(&mut self, i: usize, dt: f32, ground: &Ground) {
        let b = &mut self.birds[i];
        match &mut b.rest {
            Rest::Owl(w) => {
                let sleepy = if matches!(b.order.0, Act::Rest | Act::Sleep) {
                    0.9
                } else {
                    0.0
                };
                w.drowsy += (sleepy - w.drowsy) * (1.0 - (-0.2 * dt).exp());
                w.step(dt);
            }
            Rest::Crow(w) => match b.seat {
                Seat::Branch(k) => {
                    let y = self.perches[k].at.y;
                    w.step(dt, |_| y);
                }
                Seat::Ground(_) => w.step(dt, |p| ground.at(Vec2::new(p.x, p.z))),
            },
        }
    }

    /// What it does next.
    fn think(
        &mut self,
        i: usize,
        life: &mut Life,
        ground: &Ground,
        scares: &[(Vec3, f32)],
        meat: &[(Id, Vec2)],
    ) {
        let id = self.birds[i].id;
        let crow = matches!(self.birds[i].rest, Rest::Crow(_));
        if !life.beings[id as usize].alive {
            // Another one comes in from over the trees.
            let kind = if crow { Species::Crow } else { Species::Owl };
            self.birds[i].id = life.animal(kind, 0, nearest(life, self.birds[i].at()));
            return;
        }
        let being = &life.beings[id as usize];
        let order = being
            .trip
            .as_ref()
            .map_or((being.act, being.at), |t| (t.plan.act, t.plan.place));
        let place = life.land.places[order.1 as usize].pos;
        let was = std::mem::replace(&mut self.birds[i].order, order);
        let moved = was.1 != order.1;
        let here = self.birds[i].at();
        let flat = Vec2::new(here.x, here.z);
        let down = matches!(self.birds[i].seat, Seat::Ground(_));
        let roll = self.birds[i].roll();
        let safe = |p: Vec2| {
            scares
                .iter()
                .all(|(s, near)| Vec2::new(s.x, s.z).distance(p) > 1.4 * near)
        };
        self.birds[i].left = 2.0 + 5.0 * roll;
        if !crow {
            self.birds[i].left = 9.0 + 14.0 * roll;
            let seat = if down {
                // With what it caught, or without.
                self.branch(i, place, None)
            } else if moved {
                self.branch(i, place, None)
            } else if order.0 == Act::Mouse && roll < 0.6 {
                self.birds[i].left = 4.0;
                let turned = Vec2::from_angle(roll * 10.0 * TAU) * (3.0 + 6.0 * roll);
                self.spot(i, flat + turned, ground)
                    .filter(|s| matches!(s, Seat::Ground(p) if safe(*p)))
            } else {
                None
            };
            if let Some(seat) = seat.filter(|s| *s != self.birds[i].seat) {
                self.go(i, seat, ground);
            }
            return;
        }
        // Crows: to what lies dead, to the ground to feed, to a branch to sleep.
        let food = match order.0 {
            Act::Carcass(c) => life
                .carcasses
                .get(c as usize)
                .and_then(|c| meat.iter().find(|m| m.0 == c.of))
                .map(|m| m.1),
            _ => None,
        };
        let sleeps = matches!(order.0, Act::Rest | Act::Sleep);
        let own = Vec2::from_angle(i as f32 * 2.1) * 1.3;
        let wish = food.map_or(place + own, |m| m + 0.8 * own);
        let seat = if sleeps {
            (down || moved)
                .then(|| self.branch(i, place, None))
                .flatten()
        } else if !down || flat.distance(wish) > 9.0 {
            self.spot(i, wish, ground)
                .filter(|s| matches!(s, Seat::Ground(p) if safe(*p)))
        } else {
            None
        };
        if let Some(seat) = seat {
            if seat != self.birds[i].seat {
                self.go(i, seat, ground);
            }
            return;
        }
        if !down {
            return;
        }
        let turned = Vec2::from_angle(roll * 7.0 * TAU) * (0.5 + 1.5 * roll);
        let next = wish.lerp(flat, 0.5) + turned;
        let others: Vec<Vec3> = (0..self.birds.len())
            .filter(|&k| k != i)
            .map(|k| self.birds[k].at())
            .collect();
        let ok = ground.straight(flat, next)
            && ground.dry(next)
            && others
                .iter()
                .all(|o| Vec2::new(o.x, o.z).distance(next) > 0.5);
        if let Rest::Crow(w) = &mut self.birds[i].rest {
            w.mark = scares
                .first()
                .map(|s| s.0)
                .filter(|s| s.distance(here) < 16.0);
            if w.picking() || w.goal.is_some() {
                return;
            }
            if roll < 0.45 && w.mark.is_none() {
                w.pick(2 + (roll * 9.0) as u32);
            } else if ok {
                w.goal = Some(Vec3::new(next.x, 0.0, next.y));
            }
        }
    }
}

/// The place of Eris's that is nearest.
fn nearest(life: &Life, at: Vec3) -> u32 {
    let far = |p: &Vec2| p.distance_squared(Vec2::new(at.x, at.z));
    (0..life.land.places.len() as u32)
        .min_by(|&a, &b| {
            let [a, b] = [a, b].map(|k| far(&life.land.places[k as usize].pos));
            a.total_cmp(&b)
        })
        .unwrap_or(0)
}
