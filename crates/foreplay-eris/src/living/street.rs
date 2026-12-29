//! Real driving, near the player only.
//!
//! Away from the player a drive is one alarm at its end. Inside
//! [`World::watch`] the same drive is taken over by a driver who looks at the
//! road, keeps a distance that suits their temper, gets distracted, reacts
//! late when tired and later when drunk, honks, loses patience and goes round.
//! Nothing here is told to crash. Crashes come of not looking.
//!
//! The car itself is kept simple. A game with a full car model (Miss Daisy)
//! takes [`Car::controls`] for pedals and wheel and gives the real place back
//! with [`Street::put`].
//!
//! Following uses the Intelligent Driver Model (Treiber, Hennecke and Helbing,
//! 2000), as `foreplay_core::gpu_traffic_tiers` does; what is added here is
//! that every driver is a different person with somewhere to go.

use crate::living::land::{Land, Leg};
use crate::living::life::*;
use crate::living::story::{EventId, What};
use crate::living::world::World;
use bevy_math::Vec2;

const CAR_LENGTH: f32 = 4.5;
const LANE: f32 = 2.0;
/// Seconds of real movement per step.
const STEP: f32 = 0.125;

/// A road, and whether it is driven from `a` to `b`.
type Lane = (u32, bool);

/// How one person drives, right now.
#[derive(Clone, Copy, Debug)]
pub struct Driver {
    /// Times the speed limit.
    pub haste: f32,
    /// Seconds to the car in front.
    pub distance: f32,
    pub pull: f32,
    pub brake: f32,
    /// Seconds between looks at the road.
    pub look_every: f32,
    /// Chance each second of looking away altogether.
    pub drift_off: f32,
    /// Seconds of standing still before losing patience.
    pub patience: f32,
    /// Brakes hard when somebody follows closely, to be hit.
    pub wants_a_bump: bool,
}

impl Driver {
    /// How somebody of this nature drives with nothing special on their mind; every number but
    /// `drunk` and `sleepy` runs from 0 to 1. `able` is how well they drive.
    #[must_use]
    pub fn of(bold: f32, hot: f32, diligent: f32, able: f32, drunk: f32, sleepy: f32) -> Self {
        Self {
            haste: 0.86 + 0.32 * bold + 0.14 * hot - 0.12 * (1.0 - able),
            distance: 1.9 - 0.9 * hot - 0.3 * bold,
            pull: 1.3 + 1.4 * bold,
            brake: 2.0 + 1.0 * able,
            look_every: 0.25 + 0.3 * (1.0 - able) + 0.9 * drunk + 0.4 * sleepy,
            drift_off: 0.004 + 0.012 * (1.0 - diligent) + 0.09 * drunk + 0.05 * sleepy,
            patience: 5.0 + 22.0 * (1.0 - hot),
            wants_a_bump: false,
        }
    }
}

/// Pedals and wheel, each as `foreplay_physics::vehicle::VehicleInput` wants them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Controls {
    pub throttle: f32,
    pub brake: f32,
    pub steer: f32,
    pub horn: bool,
    pub brake_lights: bool,
}

#[derive(Clone, Debug)]
pub struct Car {
    pub id: Id,
    pub driver: Driver,
    legs: Vec<Leg>,
    leg: usize,
    /// Metres along the present leg.
    s: f32,
    pub speed: f32,
    accel: f32,
    next_look: f32,
    away_until: f32,
    /// Stands on the brake on purpose until then.
    slams_until: f32,
    stood: f32,
    /// Going round something until this much later (s).
    round_until: f32,
    /// Metres to the side of the lane.
    side: f32,
    pub horn: bool,
    heading: Vec2,
    turn: f32,
}

impl Car {
    pub fn controls(&self) -> Controls {
        Controls {
            throttle: (self.accel / 3.0).clamp(0.0, 1.0),
            brake: (-self.accel / 8.0).clamp(0.0, 1.0),
            steer: (self.turn * 2.0).clamp(-1.0, 1.0),
            horn: self.horn,
            brake_lights: self.accel < -0.4 || self.speed < 0.2,
        }
    }

    /// Current road edge index the car is driving on, if its route leg is valid.
    #[inline]
    #[must_use]
    pub fn current_road(&self) -> Option<u32> {
        self.legs.get(self.leg).map(|l| l.road)
    }

    fn lane(&self, leg: usize) -> Option<Lane> {
        self.legs.get(leg).map(|l| (l.road, l.s1 >= l.s0))
    }

    /// Metres from the start of the road in the direction of travel.
    fn along(&self, land: &Land) -> f32 {
        let l = self.legs[self.leg];
        if l.s1 >= l.s0 {
            l.s0 + self.s
        } else {
            land.roads[l.road as usize].length - l.s0 + self.s
        }
    }
}

/// Metres from the middle of a crossing to its stop lines.
const LINE: f32 = 7.0;

/// A car's way over a crossing.
#[derive(Clone, Copy, Debug)]
struct Crossing {
    node: u32,
    from: Lane,
    /// Metres to the middle, below zero once past it.
    to_go: f32,
    turning: bool,
    /// Held by a red light.
    waits: bool,
    path: (Vec2, Vec2),
}

impl Crossing {
    fn inside(&self) -> bool {
        self.to_go < LINE - 1.0
    }

    /// Whether `other` goes first where the two ways cross.
    fn gives_way_to(&self, other: &Self) -> bool {
        if self.node != other.node
            || self.from == other.from
            || other.waits
            || !cross(self.path, other.path)
        {
            return false;
        }
        // Straight on goes before turning, then whoever is nearer.
        other.inside() || (other.turning, other.to_go) < (self.turning, self.to_go)
    }
}

/// Two ways over a crossing touch, or end in the same lane.
fn cross(p: (Vec2, Vec2), q: (Vec2, Vec2)) -> bool {
    if p.1.distance_squared(q.1) < 4.0 {
        return true;
    }
    let (d, e) = (p.1 - p.0, q.1 - q.0);
    let den = d.perp_dot(e);
    if den.abs() < 1e-3 {
        return false;
    }
    let t = (q.0 - p.0).perp_dot(e) / den;
    let u = (q.0 - p.0).perp_dot(d) / den;
    (-0.1..1.1).contains(&t) && (-0.1..1.1).contains(&u)
}

fn direction(land: &Land, l: Leg) -> Vec2 {
    let r = land.roads[l.road as usize];
    (land.nodes[r.b as usize] - land.nodes[r.a as usize]).normalize_or_zero()
        * if l.s1 >= l.s0 { 1.0 } else { -1.0 }
}

/// The crossing a car is coming to, or is just leaving.
fn crossing(land: &Land, c: &Car, time: f32) -> Option<Crossing> {
    let to_end = c.legs[c.leg].length() - c.s;
    let (first, to_go) = if c.leg > 0 && c.s < LINE + 1.0 {
        (c.leg - 1, -c.s)
    } else if to_end < (c.speed * c.speed / 7.0 + 14.0).max(32.0) && c.leg + 1 < c.legs.len() {
        (c.leg, to_end)
    } else {
        return None;
    };
    let (a, b) = (c.legs[first], c.legs[first + 1]);
    let r = land.roads[a.road as usize];
    let node = if a.s1 >= a.s0 { r.b } else { r.a };
    let (d, e) = (direction(land, a), direction(land, b));
    let at = land.nodes[node as usize];
    // Too fast to stop in time goes through.
    let waits = to_go > LINE - 1.0
        && c.speed * c.speed / 8.0 < (to_go - LINE).max(0.1)
        && !Street::green(land, a.road, node, time);
    Some(Crossing {
        node,
        from: (a.road, a.s1 >= a.s0),
        to_go,
        turning: d.perp_dot(e).abs() > 0.4,
        waits,
        path: (
            at - d * LINE - d.perp() * LANE,
            at + e * LINE - e.perp() * LANE,
        ),
    })
}

/// A wreck, or the player's own car: something in a lane that others must pass.
#[derive(Clone, Copy, Debug)]
struct Block {
    pos: Vec2,
    /// The crash that left it.
    event: EventId,
    until: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Street {
    pub(crate) watch: Option<(Vec2, f32)>,
    pub cars: Vec<Car>,
    blocks: Vec<Block>,
    /// Where the player is, when they stand or drive in the street.
    pub player: Option<Vec2>,
    /// Seconds of real movement since the watch began.
    pub time: f32,
    tick: u64,
    look: f32,
    walkers: Vec<Id>,
}

impl Street {
    pub(crate) fn drop(&mut self, id: Id) {
        self.cars.retain(|c| c.id != id);
    }

    /// Where a car is and which way it points.
    pub fn place_of(&self, id: Id, land: &Land) -> Option<(Vec2, Vec2)> {
        self.cars
            .iter()
            .find(|c| c.id == id)
            .map(|c| place(land, c))
    }

    /// Zero-allocation `O(C)` iterator over `(car_id, road_edge)` for all active cars.
    #[inline]
    pub fn iter_car_roads(&self) -> impl Iterator<Item = (Id, u32)> + '_ {
        self.cars
            .iter()
            .filter_map(|c| c.current_road().map(|road| (c.id, road)))
    }

    /// Takes the place of a car from a real car model: metres moved on along its way and its speed.
    pub fn put(&mut self, id: Id, moved: f32, speed: f32) {
        if let Some(c) = self.cars.iter_mut().find(|c| c.id == id) {
            c.s += moved;
            c.speed = speed;
        }
    }

    /// Whether the light at the end of this road is green, by the clock.
    pub fn green(land: &Land, road: u32, node: u32, time: f32) -> bool {
        if land.joins[node as usize].len() < 3 {
            return true;
        }
        let r = land.roads[road as usize];
        let d = land.nodes[r.b as usize] - land.nodes[r.a as usize];
        let t = (time + (node * 13 % 44) as f32) % 44.0;
        if d.x.abs() > d.y.abs() {
            t < 19.0
        } else {
            (22.0..41.0).contains(&t)
        }
    }
}

fn place(land: &Land, c: &Car) -> (Vec2, Vec2) {
    let lane = land.roads[c.legs[c.leg].road as usize].lane();
    way(land, &c.legs, c.leg, c.s, c.side - lane)
}

/// The point `s` metres along a leg, `side` metres left of the middle, and the way it points.
/// Corners are rounded.
pub(crate) fn way(land: &Land, legs: &[Leg], leg: usize, s: f32, side: f32) -> (Vec2, Vec2) {
    let l = legs[leg];
    let dir = direction(land, l);
    let s = s.min(l.length());
    let corner = if s < LINE && leg > 0 {
        Some((leg - 1, leg, s + LINE))
    } else if l.length() - s < LINE && leg + 1 < legs.len() {
        Some((leg, leg + 1, LINE - (l.length() - s)))
    } else {
        None
    };
    if let Some((from, to, gone)) = corner {
        let (d, e) = (direction(land, legs[from]), direction(land, legs[to]));
        if d.perp_dot(e).abs() > 0.4 {
            let f = legs[from];
            let r = land.roads[f.road as usize];
            let at = land.nodes[if f.s1 >= f.s0 { r.b } else { r.a } as usize];
            let (a, b, c) = (
                at - d * LINE + d.perp() * side,
                at + (d.perp() + e.perp()) * side,
                at + e * LINE + e.perp() * side,
            );
            let t = gone / (2.0 * LINE);
            let p = a.lerp(b, t).lerp(b.lerp(c, t), t);
            return (p, (b - a).lerp(c - b, t).normalize_or(dir));
        }
    }
    let ahead = if l.s1 >= l.s0 { 1.0 } else { -1.0 };
    (
        land.on_road(l.road, l.s0 + s * ahead) + dir.perp() * side,
        dir,
    )
}

/// Where somebody on foot is, `s` metres along a leg, and the way they look. The pavement is
/// shorter than the road on the inside of a corner and longer on the outside, so the whole
/// leg is spread over it and nobody halts at the corner.
pub(crate) fn on_foot(land: &Land, legs: &[Leg], leg: usize, s: f32, id: u32) -> (Vec2, Vec2) {
    let l = legs[leg];
    let dir = direction(land, l);
    let side = |l: Leg| -land.roads[l.road as usize].walk(id);
    // How far past the junction the two pavements meet, along the first and the second.
    let meet = |from: Leg, to: Leg| {
        let (d, e) = (direction(land, from), direction(land, to));
        let (sin, cos) = (d.perp_dot(e), d.dot(e));
        if sin.abs() < 0.4 {
            return (0.0, 0.0);
        }
        let (p, q) = (side(from), side(to));
        let within = |x: f32, l: Leg| x.clamp(-0.45 * l.length(), 0.45 * l.length());
        (
            within((p * cos - q) / sin, from),
            within((p - q * cos) / sin, to),
        )
    };
    let start = if leg > 0 {
        meet(legs[leg - 1], l).1
    } else {
        0.0
    };
    let end = l.length() + legs.get(leg + 1).map_or(0.0, |&n| meet(l, n).0);
    let along = start + (end - start) * (s / l.length().max(0.01)).clamp(0.0, 1.0);
    (
        land.on_road(l.road, l.s0) + dir * along + dir.perp() * side(l),
        dir,
    )
}

impl World {
    pub(crate) fn release_street(&mut self) {
        for c in std::mem::take(&mut self.street.cars) {
            self.give_back(&c);
        }
        self.street.blocks.clear();
    }

    /// The rest of the drive is one alarm again.
    fn give_back(&mut self, c: &Car) {
        let left: f32 = c.legs[c.leg].length() - c.s
            + c.legs[c.leg + 1..].iter().map(|l| l.length()).sum::<f32>();
        let seconds = c.legs[c.leg..]
            .iter()
            .map(|l| l.length() / self.land.roads[l.road as usize].limit * 1.2 + 5.0)
            .sum::<f32>();
        let seconds = (seconds * self.rules.pace).max(3.0);
        let now = self.now;
        let Some(t) = self.beings[c.id as usize].trip.as_mut() else {
            return;
        };
        let total: f32 = t.legs.iter().map(|l| l.length()).sum();
        t.held = false;
        t.crash = false;
        t.arrive = now + seconds as Time;
        // Set back the start so that the place on the way stays the same.
        let part = (left / total.max(1.0)).clamp(0.02, 1.0);
        t.left = now.saturating_sub((seconds * (1.0 - part) / part) as Time);
        let arrive = t.arrive;
        self.alarm(c.id, arrive);
    }

    fn take_over(&mut self, centre: Vec2, radius: f32) {
        for town in 0..self.driving.len() {
            for i in 0..self.driving[town].len() {
                let id = self.driving[town][i];
                if self.beings[id as usize]
                    .trip
                    .as_ref()
                    .is_none_or(|t| t.held || t.legs.is_empty())
                    || self.position(id).distance_squared(centre) > radius * radius
                {
                    continue;
                }
                let driver = self.driver(id);
                let Some(t) = self.beings[id as usize].trip.as_mut() else {
                    continue;
                };
                let total: f32 = t.legs.iter().map(|l| l.length()).sum();
                let mut go = total
                    * ((self.now.saturating_sub(t.left)) as f32
                        / (t.arrive - t.left).max(1) as f32)
                        .clamp(0.0, 0.999);
                let mut leg = 0;
                while leg + 1 < t.legs.len() && go > t.legs[leg].length() {
                    go -= t.legs[leg].length();
                    leg += 1;
                }
                t.held = true;
                t.crash = false;
                let from_start = leg == 0 && go < 3.0;
                let limit = self.land.roads[t.legs[leg].road as usize].limit;
                let car = Car {
                    id,
                    driver,
                    legs: t.legs.clone(),
                    leg,
                    s: go,
                    speed: if from_start { 0.0 } else { limit * 0.8 },
                    accel: 0.0,
                    next_look: 0.0,
                    away_until: 0.0,
                    slams_until: 0.0,
                    stood: 0.0,
                    round_until: 0.0,
                    side: 0.0,
                    horn: false,
                    heading: Vec2::X,
                    turn: 0.0,
                };
                // Waits at the kerb for a gap.
                let along = car.along(&self.land);
                let lane = car.lane(leg);
                let clash = self.street.cars.iter().any(|o| {
                    o.lane(o.leg) == lane
                        && (o.along(&self.land) - along).abs() < CAR_LENGTH + 5.0 + o.speed
                });
                if clash {
                    t.held = false;
                    let (left, arrive) = (t.left + 4, t.arrive + 4);
                    t.left = left;
                    t.arrive = arrive;
                    self.alarm(id, arrive);
                } else {
                    self.street.cars.push(car);
                }
            }
        }
    }

    /// Moves the watched street by `seconds` of game time.
    pub(crate) fn drive(&mut self, seconds: f32) {
        let Some((centre, radius)) = self.street.watch else {
            return;
        };
        let mut left = seconds / self.rules.pace;
        self.take_over(centre, radius);
        self.street.look -= left;
        if self.street.look <= 0.0 {
            self.street.look = 1.0;
            self.street.walkers = self
                .travelling
                .iter()
                .copied()
                .filter(|&i| {
                    let b = &self.beings[i as usize];
                    b.alive
                        && b.trip.as_ref().is_some_and(|t| t.mode == Mode::Wild)
                        && !matches!(b.soul, Soul::Animal(s) if s.flies())
                        && self.position(i).distance_squared(centre) < radius * radius
                })
                .collect();
        }
        while left > 1e-4 {
            let dt = left.min(STEP);
            left -= dt;
            self.drive_step(dt);
        }
        for i in (0..self.street.cars.len()).rev() {
            let (p, _) = place(&self.land, &self.street.cars[i]);
            if p.distance(centre) > radius * 1.2 {
                let c = self.street.cars.swap_remove(i);
                self.give_back(&c);
            }
        }
    }

    fn drive_step(&mut self, dt: f32) {
        self.street.time += dt;
        self.street.tick = self.street.tick.wrapping_add(1);
        let mut rng = crate::living::rng::Rng::new(
            self.seed ^ 0x57ae_e700 ^ self.street.tick.wrapping_mul(0xa24b_aed4_963e_e407),
        );
        let time = self.street.time;
        self.street.blocks.retain(|b| b.until > time);
        let n = self.street.cars.len();
        let places: Vec<(Vec2, Vec2)> = self
            .street
            .cars
            .iter()
            .map(|c| place(&self.land, c))
            .collect();
        let lanes: Vec<(Option<Lane>, f32, f32)> = self
            .street
            .cars
            .iter()
            .map(|c| (c.lane(c.leg), c.along(&self.land), c.speed))
            .collect();
        let mut ways: Vec<Option<Crossing>> = self
            .street
            .cars
            .iter()
            .map(|c| crossing(&self.land, c, time))
            .collect();
        // A car stuck behind a standing one goes nowhere, so nobody waits for it.
        for i in 0..n {
            let behind = |w: &Crossing| {
                !w.inside()
                    && ways
                        .iter()
                        .zip(&lanes)
                        .filter(|(_, l)| l.2 < 1.0)
                        .filter_map(|(o, _)| *o)
                        .any(|o| {
                            o.node == w.node && o.from == w.from && !o.inside() && o.to_go < w.to_go
                        })
            };
            if ways[i].as_ref().is_some_and(behind)
                && let Some(w) = &mut ways[i]
            {
                w.waits = true;
            }
        }
        let animals: Vec<(Id, Vec2)> = self
            .street
            .walkers
            .iter()
            .filter(|&&i| self.beings[i as usize].alive && self.beings[i as usize].trip.is_some())
            .map(|&i| (i, self.position(i)))
            .collect();
        let elsewhere: Vec<bool> = self
            .street
            .cars
            .iter()
            .map(|c| c.away_until > time)
            .collect();
        let mut done = Vec::new();
        let mut went_round = Vec::new();
        for i in 0..n {
            let mut roll = [0.0; 2];
            for r in &mut roll {
                *r = rng.unit();
            }
            let land = &self.land;
            let c = &mut self.street.cars[i];
            let road = land.roads[c.legs[c.leg].road as usize];
            // Everybody stares at a wreck.
            let stare = self
                .street
                .blocks
                .iter()
                .any(|b| b.pos.distance_squared(places[i].0) < 900.0);
            let away = c.driver.drift_off * if stare { 6.0 } else { 1.0 };
            if time >= c.away_until && roll[0] < away * dt {
                c.away_until = time + 0.8 + 2.4 * roll[1];
            }
            if time >= c.next_look && time >= c.away_until {
                c.next_look = time + c.driver.look_every;
                let (mut gap, mut ahead_speed) = (f32::INFINITY, 0.0);
                let mut in_the_way = false;
                let mut see = |g: f32, v: f32, block: bool| {
                    if g < gap {
                        gap = g;
                        ahead_speed = v;
                        in_the_way = block;
                    }
                };
                // Cars ahead, on this road and the next two.
                let mut before = -c.along(land);
                for k in c.leg..(c.leg + 3).min(c.legs.len()) {
                    let lane = c.lane(k);
                    for (j, l) in lanes.iter().enumerate() {
                        let ahead = before + l.1;
                        if j != i && l.0 == lane && (ahead > 0.1 || ahead == 0.1 && j < i) {
                            see(ahead - CAR_LENGTH, l.2, false);
                        }
                    }
                    before += land.roads[c.legs[k].road as usize].length;
                    if before > 90.0 {
                        break;
                    }
                }
                // The light at the end of this road.
                let l = c.legs[c.leg];
                let to_end = l.length() - c.s;
                let last = c.leg + 1 == c.legs.len();
                if !last {
                    let node = if l.s1 >= l.s0 { road.b } else { road.a };
                    let line = to_end - LINE;
                    let can_stop = c.speed * c.speed / (2.0 * 4.0) < line.max(0.0);
                    if line > -1.0
                        && !Street::green(land, l.road, node, time)
                        && (can_stop || line > 25.0 || c.speed < 1.0)
                    {
                        see(line.max(0.1), 0.0, false);
                    }
                    // Whoever has the right of way there.
                    if let Some(me) = ways[i].filter(|w| !w.inside())
                        && can_stop
                        && (ways.iter().enumerate().any(|(j, o)| j != i && o.is_some_and(|o| me.gives_way_to(&o)))
                            // Nor does anybody stop in the middle of it.
                            || lanes.iter().enumerate().any(|(j, l)| j != i && l.0 == c.lane(c.leg + 1) && l.1 < LINE + CAR_LENGTH * 1.6 && l.2 < 1.0))
                    {
                        see(line.max(0.1), 0.0, false);
                    }
                }
                // Anything standing or walking in the road, wrecks and the player.
                let (p, h) = places[i];
                let passing = time < c.round_until;
                let things = animals
                    .iter()
                    .map(|a| (a.1, false))
                    .chain(self.street.blocks.iter().map(|b| (b.pos, true)))
                    .chain(self.street.player.iter().map(|p| (*p, true)));
                for (q, block) in things {
                    let d = q - p;
                    let (f, s) = (d.dot(h), d.perp_dot(h).abs());
                    if f > 0.0 && f < 60.0 && s < 2.3 && !(block && passing) {
                        see(f - 3.0, 0.0, block);
                    }
                }
                let turning = if to_end < 14.0 && ways[i].is_some_and(|w| w.turning) {
                    0.5
                } else {
                    1.0
                };
                let ends = if last {
                    (0.12 + to_end / 22.0).min(1.0)
                } else {
                    1.0
                };
                let want = (road.limit
                    * c.driver.haste
                    * turning
                    * ends
                    * if passing { 0.45 } else { 1.0 })
                .max(0.8);
                let free = 1.0 - (c.speed / want).powi(4);
                let close = if gap.is_finite() {
                    let dv = c.speed - ahead_speed;
                    let keep = 2.0
                        + (c.speed * c.driver.distance
                            + c.speed * dv / (2.0 * (c.driver.pull * c.driver.brake).sqrt()))
                        .max(0.0);
                    (keep / gap.max(0.2)).powi(2)
                } else {
                    0.0
                };
                c.accel = (c.driver.pull * (free - close)).clamp(-8.0, 3.5);
                // Standing behind something that will not move.
                if c.speed < 0.4 && gap < 12.0 && in_the_way {
                    c.stood += c.driver.look_every;
                } else if c.speed > 2.0 {
                    c.stood = 0.0;
                }
                c.horn = in_the_way
                    && c.stood > c.driver.patience * 0.4
                    && (time * 0.7 + i as f32).fract() < 0.3;
                if in_the_way
                    && c.stood > c.driver.patience * if last || to_end > 25.0 { 1.0 } else { 3.0 }
                {
                    // Nobody waits for an hour. Pass when the other side is clear.
                    let back = c.lane(c.leg).map(|l| (l.0, !l.1));
                    let mine = c.along(land);
                    let clear = lanes.iter().all(|l| {
                        l.0 != back || {
                            let theirs = road.length - l.1;
                            !(theirs > mine - 8.0 && theirs < mine + 55.0)
                        }
                    });
                    if clear {
                        c.round_until = time + 7.0;
                        c.stood = 0.0;
                        went_round.push(c.id);
                    }
                }
            }
            if c.driver.wants_a_bump && time >= c.slams_until && c.speed > 7.0 {
                let (lane, mine) = (c.lane(c.leg), c.along(land));
                // Close behind and quick, or looking at something else.
                let follows = |(l, away): (&(Option<Lane>, f32, f32), &bool)| {
                    let gap = mine - l.1 - CAR_LENGTH;
                    l.0 == lane
                        && l.2 > 6.0
                        && gap > 1.0
                        && gap < if *away { 16.0 } else { l.2 * 0.8 }
                };
                if lanes.iter().zip(&elsewhere).any(follows) {
                    c.slams_until = time + 2.5;
                }
            }
            if time < c.slams_until {
                c.accel = -8.0;
            }
            c.speed = (c.speed + c.accel * dt).max(0.0);
            c.s += c.speed * dt;
            let side = if time < c.round_until { 3.6 } else { 0.0 };
            c.side += (side - c.side).clamp(-1.6 * dt, 1.6 * dt);
            while c.s >= c.legs[c.leg].length() {
                if c.leg + 1 == c.legs.len() {
                    done.push(c.id);
                    break;
                }
                c.s -= c.legs[c.leg].length();
                c.leg += 1;
            }
            let old = c.heading;
            c.heading = place(land, c).1;
            c.turn = old.perp_dot(c.heading) / dt.max(1e-3);
        }
        for id in went_round {
            self.note(What::WentRound, id, None, None, 0, 0);
        }
        self.bumps(&animals);
        for id in done {
            if self.beings[id as usize].trip.is_some() {
                self.arrive(id);
            }
        }
    }

    /// Whoever touches has crashed.
    fn bumps(&mut self, animals: &[(Id, Vec2)]) {
        let time = self.street.time;
        let now: Vec<(Id, Vec2, Vec2, f32, Option<Lane>, f32)> = self
            .street
            .cars
            .iter()
            .map(|c| {
                let (p, h) = place(&self.land, c);
                (c.id, p, h, c.speed, c.lane(c.leg), c.along(&self.land))
            })
            .collect();
        for (i, a) in now.iter().enumerate() {
            for &(animal, q) in animals {
                if a.3 > 3.0 && a.1.distance(q) < 1.7 && self.beings[animal as usize].alive {
                    self.hit_animal(a.0, animal);
                }
            }
            // Into a wreck, because of looking away or coming too fast.
            let wreck = self.street.blocks.iter().find(|b| {
                a.3 > 3.0
                    && b.until - time < 88.0
                    && (b.pos - a.1).dot(a.2) > 0.0
                    && b.pos.distance(a.1) < 2.6
            });
            if let Some(event) = wreck.map(|w| w.event)
                && self.beings[a.0 as usize].trip.is_some()
            {
                let event = self.crash(a.0, None, a.3 * 0.7, false, Some(event));
                self.street.blocks.push(Block {
                    pos: a.1 - a.2 * CAR_LENGTH,
                    event,
                    until: time + 90.0,
                });
                continue;
            }
            for b in &now[i + 1..] {
                if a.1.distance_squared(b.1) > 30.0 {
                    continue;
                }
                let same = a.4 == b.4;
                let hit = if same {
                    (a.5 - b.5).abs() < CAR_LENGTH - 0.3 && (a.5 - b.5).abs() > 0.0
                } else {
                    a.2.perp_dot(b.2).abs() > 0.5 && a.1.distance(b.1) < 2.6
                };
                let speed = (a.2 * a.3 - b.2 * b.3).length();
                if !hit
                    || speed < 1.2
                    || self.beings[a.0 as usize].trip.is_none()
                    || self.beings[b.0 as usize].trip.is_none()
                {
                    continue;
                }
                // The one behind, or the one who was faster, is to blame.
                let a_first = if same { a.5 < b.5 } else { a.3 > b.3 };
                let (x, y) = if a_first { (a, b) } else { (b, a) };
                let on_purpose = same
                    && self
                        .street
                        .cars
                        .iter()
                        .any(|c| c.id == y.0 && time < c.slams_until + 1.0 && c.slams_until > 0.0);
                let event = self.crash(x.0, Some(y.0), speed * 0.5, on_purpose, None);
                self.street.blocks.push(Block {
                    pos: y.1,
                    event,
                    until: time + 90.0,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::living::land::PlaceKind;

    #[test]
    fn drive_step_uses_isolated_rng() {
        let mut w = World::small(7);
        w.rules.mishaps = 0.0;
        let bar = w.land.in_town(0, PlaceKind::Bar).next().unwrap();
        let spot = w.land.places[bar as usize].pos;
        w.watch(Some((spot, 700.0)));
        w.advance(7 * HOUR);
        let mut found = false;
        for _ in 0..1800 {
            w.advance(1);
            if !w.street.cars.is_empty() {
                found = true;
                break;
            }
        }
        assert!(found, "expected at least one watched car");
        let events_before = w.book.events.len();
        let mut probe = w.rng.clone();
        let expected = probe.bits();
        w.drive_step(STEP);
        assert_eq!(w.book.events.len(), events_before, "no crash expected");
        assert_eq!(w.rng.bits(), expected, "drive_step leaked world rng");
    }
}
