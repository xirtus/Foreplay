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
use std::collections::HashMap;

const CAR_LENGTH: f32 = 4.5;
const LANE: f32 = 2.0;
/// Seconds of real movement per step.
const STEP: f32 = 0.125;
/// Cell edge length (metres) for the `bumps()` spatial hash grid.
///
/// Every car-car collision in `bumps()` requires `distance_squared <= 30.0`,
/// i.e. Euclidean distance `<= sqrt(30.0) ≈ 5.477 m`. Because
/// `BUMP_CELL_SIZE = 16.0 > sqrt(30.0)` (an exact power of two, so
/// `1.0 / 16.0 = 0.0625` is exact in IEEE 754 `f32`), any two cars within
/// collision range differ by at most `0.343 < 1.0` cells on each axis, hence
/// `|cell_x(a) - cell_x(b)| <= 1` and `|cell_y(a) - cell_y(b)| <= 1`.
/// Scanning each occupied cell plus its 4 forward neighbors visits every
/// candidate pair `(i, j)` with `i < j` at most once and misses zero pairs.
const BUMP_CELL_SIZE: f32 = 16.0;
const BUMP_INV_CELL_SIZE: f32 = 1.0 / BUMP_CELL_SIZE;
const BUMP_MAX_DIST_SQ: f32 = 30.0;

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

#[derive(Clone, Copy, Debug)]
struct LaneEntry {
    lane: Lane,
    along: f32,
    speed: f32,
    car_idx: usize,
}

#[derive(Clone, Copy, Debug)]
struct BumpCar {
    id: Id,
    pos: Vec2,
    heading: Vec2,
    speed: f32,
    lane: Option<Lane>,
    along: f32,
    slams_ready: bool,
}

#[derive(Clone, Debug, Default)]
struct StreetScratch {
    places: Vec<(Vec2, Vec2)>,
    lanes: Vec<(Option<Lane>, f32, f32)>,
    ways: Vec<Option<Crossing>>,
    animals: Vec<(Id, Vec2)>,
    animal_order: Vec<(f32, usize)>,
    block_order: Vec<(f32, usize)>,
    bump_hits: Vec<usize>,
    elsewhere: Vec<bool>,
    done: Vec<Id>,
    went_round: Vec<Id>,
    now: Vec<BumpCar>,
    lane_order: Vec<LaneEntry>,
    node_order: Vec<(u32, usize)>,
    bump_cells: Vec<(i32, i32, usize)>,
    bump_pairs: Vec<(usize, usize)>,
}

impl StreetScratch {
    fn clear(&mut self) {
        self.places.clear();
        self.lanes.clear();
        self.ways.clear();
        self.animals.clear();
        self.animal_order.clear();
        self.block_order.clear();
        self.bump_hits.clear();
        self.elsewhere.clear();
        self.done.clear();
        self.went_round.clear();
        self.now.clear();
        self.lane_order.clear();
        self.node_order.clear();
        self.bump_cells.clear();
        self.bump_pairs.clear();
    }
}

#[inline]
fn x_range_slice(order: &[(f32, usize)], x: f32, r: f32) -> &[(f32, usize)] {
    if !x.is_finite() || order.is_empty() {
        return &[];
    }
    let lo = x - r;
    let hi = x + r;
    let start = order.partition_point(|&(qx, _)| qx < lo);
    let tail = &order[start..];
    let len = tail.partition_point(|&(qx, _)| qx <= hi);
    &tail[..len]
}

#[inline]
fn lane_slice(lane_order: &[LaneEntry], lane: Lane) -> &[LaneEntry] {
    let start = lane_order.partition_point(|e| e.lane < lane);
    if start == lane_order.len() || lane_order[start].lane != lane {
        return &[];
    }
    let tail = &lane_order[start..];
    let len = tail.partition_point(|e| e.lane == lane);
    &tail[..len]
}

#[inline]
fn node_slice(node_order: &[(u32, usize)], node: u32) -> &[(u32, usize)] {
    let start = node_order.partition_point(|&(n, _)| n < node);
    if start == node_order.len() || node_order[start].0 != node {
        return &[];
    }
    let tail = &node_order[start..];
    let len = tail.partition_point(|&(n, _)| n == node);
    &tail[..len]
}

#[inline]
fn bump_cell(pos: Vec2) -> Option<(i32, i32)> {
    if !pos.x.is_finite() || !pos.y.is_finite() {
        return None;
    }
    let cx = (pos.x * BUMP_INV_CELL_SIZE).floor();
    let cy = (pos.y * BUMP_INV_CELL_SIZE).floor();
    const CELL_BOUND: f32 = 2_000_000_000.0;
    if !(-CELL_BOUND..=CELL_BOUND).contains(&cx) || !(-CELL_BOUND..=CELL_BOUND).contains(&cy) {
        return None;
    }
    Some((cx as i32, cy as i32))
}

#[inline]
fn advance_cell<'a>(
    cells: &'a [(i32, i32, usize)],
    cursor: &mut usize,
    tx: i32,
    ty: i32,
) -> &'a [(i32, i32, usize)] {
    let len = cells.len();
    let mut s = *cursor;
    while s < len && (cells[s].0, cells[s].1) < (tx, ty) {
        s += 1;
    }
    *cursor = s;
    if s == len || (cells[s].0, cells[s].1) != (tx, ty) {
        return &[];
    }
    let mut e = s + 1;
    while e < len && cells[e].0 == tx && cells[e].1 == ty {
        e += 1;
    }
    &cells[s..e]
}

#[inline]
fn emit_cross_pairs(
    now: &[BumpCar],
    cell_cars: &[(i32, i32, usize)],
    neighbor: &[(i32, i32, usize)],
    bump_pairs: &mut Vec<(usize, usize)>,
) {
    for a_cell in cell_cars {
        let i = a_cell.2;
        for b_cell in neighbor {
            let j = b_cell.2;
            let (lo, hi) = if i < j { (i, j) } else { (j, i) };
            if now[lo].pos.distance_squared(now[hi].pos) <= BUMP_MAX_DIST_SQ {
                bump_pairs.push((lo, hi));
            }
        }
    }
}

fn collect_bump_pairs(
    now: &[BumpCar],
    bump_cells: &mut Vec<(i32, i32, usize)>,
    bump_pairs: &mut Vec<(usize, usize)>,
) {
    bump_cells.clear();
    bump_cells.reserve(now.len());
    for (i, a) in now.iter().enumerate() {
        if let Some((cx, cy)) = bump_cell(a.pos) {
            bump_cells.push((cx, cy, i));
        }
    }
    bump_cells.sort_unstable();
    bump_pairs.clear();
    let cells = bump_cells.as_slice();
    let mut cell_start = 0usize;
    let mut p_1m1 = 0usize;
    let mut p_10 = 0usize;
    let mut p_11 = 0usize;
    while cell_start < cells.len() {
        let (cx, cy, _) = cells[cell_start];
        let mut cell_end = cell_start + 1;
        while cell_end < cells.len() && cells[cell_end].0 == cx && cells[cell_end].1 == cy {
            cell_end += 1;
        }
        let cell_cars = &cells[cell_start..cell_end];
        // Same-cell pairs (cells are sorted by car_idx, so i < j holds).
        for (offset, a_cell) in cell_cars.iter().enumerate() {
            let i = a_cell.2;
            let pi = now[i].pos;
            for b_cell in &cell_cars[offset + 1..] {
                let j = b_cell.2;
                if pi.distance_squared(now[j].pos) <= BUMP_MAX_DIST_SQ {
                    bump_pairs.push((i, j));
                }
            }
        }
        // Four forward neighbor cells visit every unordered adjacent cell pair once,
        // so emitted pairs are strictly disjoint and need no deduplication.
        if cell_end < cells.len() {
            if cells[cell_end].0 == cx && cells[cell_end].1 == cy + 1 {
                let mut e = cell_end + 1;
                while e < cells.len() && cells[e].0 == cx && cells[e].1 == cy + 1 {
                    e += 1;
                }
                emit_cross_pairs(now, cell_cars, &cells[cell_end..e], bump_pairs);
            }
            p_1m1 = p_1m1.max(cell_end);
            let n_1m1 = advance_cell(cells, &mut p_1m1, cx + 1, cy - 1);
            if !n_1m1.is_empty() {
                emit_cross_pairs(now, cell_cars, n_1m1, bump_pairs);
            }
            p_10 = p_10.max(p_1m1);
            let n_10 = advance_cell(cells, &mut p_10, cx + 1, cy);
            if !n_10.is_empty() {
                emit_cross_pairs(now, cell_cars, n_10, bump_pairs);
            }
            p_11 = p_11.max(p_10);
            let n_11 = advance_cell(cells, &mut p_11, cx + 1, cy + 1);
            if !n_11.is_empty() {
                emit_cross_pairs(now, cell_cars, n_11, bump_pairs);
            }
        }
        cell_start = cell_end;
    }
    bump_pairs.sort_unstable();
}

#[derive(Clone, Debug, Default)]
pub struct Street {
    pub(crate) watch: Option<(Vec2, f32)>,
    pub cars: Vec<Car>,
    car_index: HashMap<Id, usize>,
    blocks: Vec<Block>,
    /// Where the player is, when they stand or drive in the street.
    pub player: Option<Vec2>,
    /// Seconds of real movement since the watch began.
    pub time: f32,
    tick: u64,
    look: f32,
    walkers: Vec<Id>,
    scratch: StreetScratch,
}

impl Street {
    fn push_car(&mut self, car: Car) {
        let idx = self.cars.len();
        let id = car.id;
        self.cars.push(car);
        self.car_index.insert(id, idx);
    }

    fn swap_remove_car(&mut self, idx: usize) -> Car {
        let car = self.cars.swap_remove(idx);
        self.car_index.remove(&car.id);
        if let Some(moved) = self.cars.get(idx) {
            self.car_index.insert(moved.id, idx);
        }
        car
    }

    fn clear_cars(&mut self) -> Vec<Car> {
        self.car_index.clear();
        std::mem::take(&mut self.cars)
    }

    fn rebuild_car_index(&mut self) {
        self.car_index.clear();
        self.car_index.reserve(self.cars.len());
        for (idx, c) in self.cars.iter().enumerate() {
            self.car_index.insert(c.id, idx);
        }
    }

    pub(crate) fn drop(&mut self, id: Id) {
        let before = self.cars.len();
        self.cars.retain(|c| c.id != id);
        if self.cars.len() != before {
            self.rebuild_car_index();
        }
    }

    /// Where a car is and which way it points.
    pub fn place_of(&self, id: Id, land: &Land) -> Option<(Vec2, Vec2)> {
        if let Some(&idx) = self.car_index.get(&id)
            && let Some(c) = self.cars.get(idx)
            && c.id == id
        {
            return Some(place(land, c));
        }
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
        if let Some(&idx) = self.car_index.get(&id)
            && let Some(c) = self.cars.get_mut(idx)
            && c.id == id
        {
            c.s += moved;
            c.speed = speed;
            return;
        }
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
        for c in self.street.clear_cars() {
            self.give_back(&c);
        }
        self.street.blocks.clear();
        self.street.scratch.clear();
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
        let mut lane_index_ready = false;
        let mut max_car_speed = 0.0_f32;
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
                if !lane_index_ready {
                    lane_index_ready = true;
                    let lane_order = &mut self.street.scratch.lane_order;
                    lane_order.clear();
                    lane_order.reserve(self.street.cars.len());
                    for (ci, o) in self.street.cars.iter().enumerate() {
                        if o.speed > max_car_speed {
                            max_car_speed = o.speed;
                        }
                        if let Some(lane_key) = o.lane(o.leg) {
                            let o_along = o.along(&self.land);
                            if !o_along.is_nan() {
                                lane_order.push(LaneEntry {
                                    lane: lane_key,
                                    along: o_along,
                                    speed: o.speed,
                                    car_idx: ci,
                                });
                            }
                        }
                    }
                    lane_order.sort_unstable_by(|a, b| {
                        a.lane
                            .cmp(&b.lane)
                            .then_with(|| a.along.total_cmp(&b.along))
                            .then_with(|| a.car_idx.cmp(&b.car_idx))
                    });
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
                let clash = lane.is_some_and(|lane_key| {
                    if along.is_nan() {
                        return false;
                    }
                    let max_reach = CAR_LENGTH + 5.0 + max_car_speed;
                    let on_lane = lane_slice(&self.street.scratch.lane_order, lane_key);
                    let start = on_lane.partition_point(|e| e.along < along - max_reach);
                    for e in &on_lane[start..] {
                        if e.along >= along + max_reach {
                            break;
                        }
                        if (e.along - along).abs() < CAR_LENGTH + 5.0 + e.speed {
                            return true;
                        }
                    }
                    false
                });
                if clash {
                    t.held = false;
                    let (left, arrive) = (t.left + 4, t.arrive + 4);
                    t.left = left;
                    t.arrive = arrive;
                    self.alarm(id, arrive);
                } else {
                    let car_idx = self.street.cars.len();
                    let speed = car.speed;
                    self.street.push_car(car);
                    if speed > max_car_speed {
                        max_car_speed = speed;
                    }
                    if let Some(lane_key) = lane
                        && !along.is_nan()
                    {
                        let lane_order = &mut self.street.scratch.lane_order;
                        let pos = lane_order.partition_point(|e| {
                            e.lane
                                .cmp(&lane_key)
                                .then_with(|| e.along.total_cmp(&along))
                                .then_with(|| e.car_idx.cmp(&car_idx))
                                .is_lt()
                        });
                        lane_order.insert(
                            pos,
                            LaneEntry {
                                lane: lane_key,
                                along,
                                speed,
                                car_idx,
                            },
                        );
                    }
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
            let mut walkers = std::mem::take(&mut self.street.walkers);
            walkers.clear();
            walkers.extend(self.travelling.iter().copied().filter(|&i| {
                let b = &self.beings[i as usize];
                b.alive
                    && b.trip.as_ref().is_some_and(|t| t.mode == Mode::Wild)
                    && !matches!(b.soul, Soul::Animal(s) if s.flies())
                    && self.position(i).distance_squared(centre) < radius * radius
            }));
            self.street.walkers = walkers;
        }
        while left > 1e-4 {
            let dt = left.min(STEP);
            left -= dt;
            self.drive_step(dt);
        }
        for i in (0..self.street.cars.len()).rev() {
            let (p, _) = place(&self.land, &self.street.cars[i]);
            if p.distance(centre) > radius * 1.2 {
                let c = self.street.swap_remove_car(i);
                self.give_back(&c);
            }
        }
    }

    fn drive_step(&mut self, dt: f32) {
        self.street.time += dt;
        self.street.tick = self.street.tick.wrapping_add(1);
        let time = self.street.time;
        self.street.blocks.retain(|b| b.until > time);
        let n = self.street.cars.len();
        if n == 0 {
            return;
        }
        if self.street.car_index.len() != n {
            self.street.rebuild_car_index();
        }
        let mut rng = crate::living::rng::Rng::new(
            self.seed ^ 0x57ae_e700 ^ self.street.tick.wrapping_mul(0xa24b_aed4_963e_e407),
        );
        let mut scratch = std::mem::take(&mut self.street.scratch);
        scratch.places.clear();
        scratch.places.reserve(n);
        scratch.lanes.clear();
        scratch.lanes.reserve(n);
        scratch.ways.clear();
        scratch.ways.reserve(n);
        scratch.elsewhere.clear();
        scratch.elsewhere.reserve(n);
        scratch.lane_order.clear();
        scratch.lane_order.reserve(n);
        scratch.node_order.clear();
        scratch.node_order.reserve(n);
        let mut max_speed = 0.0_f32;
        for (i, c) in self.street.cars.iter().enumerate() {
            scratch.places.push(place(&self.land, c));
            let lane = c.lane(c.leg);
            let along = c.along(&self.land);
            if c.speed > max_speed {
                max_speed = c.speed;
            }
            scratch.lanes.push((lane, along, c.speed));
            if let Some(lane_key) = lane
                && !along.is_nan()
            {
                scratch.lane_order.push(LaneEntry {
                    lane: lane_key,
                    along,
                    speed: c.speed,
                    car_idx: i,
                });
            }
            let way = crossing(&self.land, c, time);
            if let Some(w) = way {
                scratch.node_order.push((w.node, i));
            }
            scratch.ways.push(way);
            scratch.elsewhere.push(c.away_until > time);
        }
        scratch.lane_order.sort_unstable_by(|a, b| {
            a.lane
                .cmp(&b.lane)
                .then_with(|| a.along.total_cmp(&b.along))
                .then_with(|| a.car_idx.cmp(&b.car_idx))
        });
        scratch.node_order.sort_unstable();
        // A car stuck behind a standing one goes nowhere, so nobody waits for it.
        for i in 0..n {
            if let Some(w) = scratch.ways[i]
                && !w.inside()
            {
                let behind = node_slice(&scratch.node_order, w.node)
                    .iter()
                    .any(|&(_, j)| {
                        scratch.lanes[j].2 < 1.0
                            && scratch.ways[j].is_some_and(|o| {
                                o.from == w.from && !o.inside() && o.to_go < w.to_go
                            })
                    });
                if behind && let Some(wm) = &mut scratch.ways[i] {
                    wm.waits = true;
                }
            }
        }
        scratch.animals.clear();
        scratch.animals.reserve(self.street.walkers.len());
        scratch.animal_order.clear();
        scratch.animal_order.reserve(self.street.walkers.len());
        for &id in &self.street.walkers {
            let b = &self.beings[id as usize];
            if b.alive && b.trip.is_some() {
                let pos = self.position(id);
                let idx = scratch.animals.len();
                scratch.animals.push((id, pos));
                if pos.x.is_finite() {
                    scratch.animal_order.push((pos.x, idx));
                }
            }
        }
        scratch
            .animal_order
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        scratch.block_order.clear();
        scratch.block_order.reserve(self.street.blocks.len());
        for (idx, b) in self.street.blocks.iter().enumerate() {
            if b.pos.x.is_finite() {
                scratch.block_order.push((b.pos.x, idx));
            }
        }
        scratch
            .block_order
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        scratch.done.clear();
        scratch.went_round.clear();
        let max_follow_gap = (max_speed * 0.8).max(16.0);
        for i in 0..n {
            let mut roll = [0.0; 2];
            for r in &mut roll {
                *r = rng.unit();
            }
            let land = &self.land;
            let c = &mut self.street.cars[i];
            let road = land.roads[c.legs[c.leg].road as usize];
            // Everybody stares at a wreck.
            let pos_i = scratch.places[i].0;
            let stare = x_range_slice(&scratch.block_order, pos_i.x, 30.001)
                .iter()
                .any(|&(_, bi)| self.street.blocks[bi].pos.distance_squared(pos_i) < 900.0);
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
                    if let Some(lane) = c.lane(k)
                        && !before.is_nan()
                    {
                        let on_lane = lane_slice(&scratch.lane_order, lane);
                        let start = on_lane.partition_point(|e| before + e.along < 0.1);
                        let mut best_g = f32::INFINITY;
                        let mut best_j = usize::MAX;
                        let mut best_v = 0.0;
                        for e in &on_lane[start..] {
                            let ahead = before + e.along;
                            let g = ahead - CAR_LENGTH;
                            if best_j != usize::MAX && g > best_g {
                                break;
                            }
                            if e.car_idx != i
                                && (ahead > 0.1 || (ahead == 0.1 && e.car_idx < i))
                                && (g < best_g || (g == best_g && e.car_idx < best_j))
                            {
                                best_g = g;
                                best_j = e.car_idx;
                                best_v = scratch.lanes[e.car_idx].2;
                            }
                        }
                        if best_j != usize::MAX {
                            see(best_g, best_v, false);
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
                    if let Some(me) = scratch.ways[i].filter(|w| !w.inside())
                        && can_stop
                        && (node_slice(&scratch.node_order, me.node)
                            .iter()
                            .any(|&(_, j)| {
                                j != i && scratch.ways[j].is_some_and(|o| me.gives_way_to(&o))
                            })
                            // Nor does anybody stop in the middle of it.
                            || c.lane(c.leg + 1).is_some_and(|next_lane| {
                                let box_limit = LINE + CAR_LENGTH * 1.6;
                                lane_slice(&scratch.lane_order, next_lane)
                                    .iter()
                                    .take_while(|e| e.along < box_limit)
                                    .any(|e| e.car_idx != i && scratch.lanes[e.car_idx].2 < 1.0)
                            }))
                    {
                        see(line.max(0.1), 0.0, false);
                    }
                }
                // Anything standing or walking in the road, wrecks and the player.
                let (p, h) = scratch.places[i];
                let passing = time < c.round_until;
                for &(_, ai) in x_range_slice(&scratch.animal_order, p.x, 60.2) {
                    let d = scratch.animals[ai].1 - p;
                    let (f, s) = (d.dot(h), d.perp_dot(h).abs());
                    if f > 0.0 && f < 60.0 && s < 2.3 {
                        see(f - 3.0, 0.0, false);
                    }
                }
                if !passing {
                    for &(_, bi) in x_range_slice(&scratch.block_order, p.x, 60.2) {
                        let d = self.street.blocks[bi].pos - p;
                        let (f, s) = (d.dot(h), d.perp_dot(h).abs());
                        if f > 0.0 && f < 60.0 && s < 2.3 {
                            see(f - 3.0, 0.0, true);
                        }
                    }
                    if let Some(q) = self.street.player {
                        let d = q - p;
                        let (f, s) = (d.dot(h), d.perp_dot(h).abs());
                        if f > 0.0 && f < 60.0 && s < 2.3 {
                            see(f - 3.0, 0.0, true);
                        }
                    }
                }
                let turning = if to_end < 14.0 && scratch.ways[i].is_some_and(|w| w.turning) {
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
                    let clear = back.is_none_or(|back_lane| {
                        if mine.is_nan() || road.length.is_nan() {
                            return true;
                        }
                        let on_back = lane_slice(&scratch.lane_order, back_lane);
                        let lo = mine - 8.0;
                        let hi = mine + 55.0;
                        let start = on_back.partition_point(|e| road.length - e.along >= hi);
                        on_back.get(start).is_none_or(|e| {
                            let theirs = road.length - e.along;
                            !(theirs > lo && theirs < hi)
                        })
                    });
                    if clear {
                        c.round_until = time + 7.0;
                        c.stood = 0.0;
                        scratch.went_round.push(c.id);
                    }
                }
            }
            if c.driver.wants_a_bump && time >= c.slams_until && c.speed > 7.0 {
                let (lane, mine) = (c.lane(c.leg), c.along(land));
                // Close behind and quick, or looking at something else.
                let followed = lane.is_some_and(|target_lane| {
                    if mine.is_nan() {
                        return false;
                    }
                    let on_lane = lane_slice(&scratch.lane_order, target_lane);
                    let start =
                        on_lane.partition_point(|e| mine - e.along - CAR_LENGTH >= max_follow_gap);
                    let tail_end =
                        on_lane[start..].partition_point(|e| mine - e.along - CAR_LENGTH > 1.0);
                    on_lane[start..start + tail_end].iter().any(|e| {
                        let l = scratch.lanes[e.car_idx];
                        let away = scratch.elsewhere[e.car_idx];
                        let gap = mine - l.1 - CAR_LENGTH;
                        l.2 > 6.0 && gap > 1.0 && gap < if away { 16.0 } else { l.2 * 0.8 }
                    })
                });
                if followed {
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
                    scratch.done.push(c.id);
                    break;
                }
                c.s -= c.legs[c.leg].length();
                c.leg += 1;
            }
            let old = c.heading;
            c.heading = place(land, c).1;
            c.turn = old.perp_dot(c.heading) / dt.max(1e-3);
        }
        for &id in &scratch.went_round {
            self.note(What::WentRound, id, None, None, 0, 0);
        }
        self.bumps(&mut scratch);
        for &id in &scratch.done {
            if self.beings[id as usize].trip.is_some() {
                self.arrive(id);
            }
        }
        self.street.scratch = scratch;
    }

    /// Whoever touches has crashed.
    fn bumps(&mut self, scratch: &mut StreetScratch) {
        let time = self.street.time;
        scratch.now.clear();
        scratch.now.reserve(self.street.cars.len());
        for c in &self.street.cars {
            let (pos, heading) = place(&self.land, c);
            scratch.now.push(BumpCar {
                id: c.id,
                pos,
                heading,
                speed: c.speed,
                lane: c.lane(c.leg),
                along: c.along(&self.land),
                slams_ready: time < c.slams_until + 1.0 && c.slams_until > 0.0,
            });
        }
        collect_bump_pairs(
            &scratch.now,
            &mut scratch.bump_cells,
            &mut scratch.bump_pairs,
        );
        let mut pair_cursor = 0usize;
        for (i, &a) in scratch.now.iter().enumerate() {
            while pair_cursor < scratch.bump_pairs.len()
                && scratch.bump_pairs[pair_cursor].0 < i
            {
                pair_cursor += 1;
            }
            if a.speed > 3.0 {
                scratch.bump_hits.clear();
                for &(_, ai) in x_range_slice(&scratch.animal_order, a.pos.x, 1.701) {
                    let (animal, q) = scratch.animals[ai];
                    if a.pos.distance(q) < 1.7 && self.beings[animal as usize].alive {
                        scratch.bump_hits.push(ai);
                    }
                }
                if scratch.bump_hits.len() > 1 {
                    scratch.bump_hits.sort_unstable();
                }
                for k in 0..scratch.bump_hits.len() {
                    let animal = scratch.animals[scratch.bump_hits[k]].0;
                    if self.beings[animal as usize].alive {
                        self.hit_animal(a.id, animal);
                    }
                }
            }
            // Into a wreck, because of looking away or coming too fast.
            let wreck = if a.speed > 3.0 {
                x_range_slice(&scratch.block_order, a.pos.x, 2.601)
                    .iter()
                    .filter_map(|&(_, bi)| {
                        let b = self.street.blocks[bi];
                        (b.until - time < 88.0
                            && (b.pos - a.pos).dot(a.heading) > 0.0
                            && b.pos.distance(a.pos) < 2.6)
                            .then_some((bi, b.event))
                    })
                    .min_by_key(|&(bi, _)| bi)
                    .map(|(_, event)| event)
            } else {
                None
            };
            if let Some(event) = wreck
                && self.beings[a.id as usize].trip.is_some()
            {
                let event = self.crash(a.id, None, a.speed * 0.7, false, Some(event));
                self.street.blocks.push(Block {
                    pos: a.pos - a.heading * CAR_LENGTH,
                    event,
                    until: time + 90.0,
                });
                continue;
            }
            while pair_cursor < scratch.bump_pairs.len()
                && scratch.bump_pairs[pair_cursor].0 == i
            {
                let j = scratch.bump_pairs[pair_cursor].1;
                pair_cursor += 1;
                let b = scratch.now[j];
                let same = a.lane == b.lane;
                let hit = if same {
                    (a.along - b.along).abs() < CAR_LENGTH - 0.3
                        && (a.along - b.along).abs() > 0.0
                } else {
                    a.heading.perp_dot(b.heading).abs() > 0.5 && a.pos.distance(b.pos) < 2.6
                };
                let speed = (a.heading * a.speed - b.heading * b.speed).length();
                if !hit
                    || speed < 1.2
                    || self.beings[a.id as usize].trip.is_none()
                    || self.beings[b.id as usize].trip.is_none()
                {
                    continue;
                }
                // The one behind, or the one who was faster, is to blame.
                let a_first = if same { a.along < b.along } else { a.speed > b.speed };
                let (x, y) = if a_first { (a, b) } else { (b, a) };
                let on_purpose = same && y.slams_ready;
                let event = self.crash(x.id, Some(y.id), speed * 0.5, on_purpose, None);
                self.street.blocks.push(Block {
                    pos: y.pos,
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

    #[test]
    fn bump_grid_matches_quadratic_pairs_across_cell_boundaries() {
        let positions = [
            Vec2::new(0.0, 0.0),
            Vec2::new(-0.1, 0.1),
            Vec2::new(3.0, 4.0),         // dist^2 = 25.0 <= 30.0 from origin
            Vec2::new(-3.0, -4.5),       // dist^2 = 29.25 <= 30.0 from origin
            Vec2::new(15.5, 15.5),       // cell (0, 0) near top-right corner
            Vec2::new(16.5, 16.5),       // cell (1, 1) diagonal across corner
            Vec2::new(15.5, 16.5),       // cell (0, 1) north neighbor
            Vec2::new(16.5, 15.5),       // cell (1, 0) east neighbor
            Vec2::new(-16.1, 0.0),       // cell (-2, 0) near negative boundary
            Vec2::new(-15.9, 0.0),       // cell (-1, 0) across negative boundary
            Vec2::new(-16.1, 5.477_225), // dist^2 ≈ 30.0 from (-16.1, 0.0)
            Vec2::new(-16.1, 5.5),       // dist^2 = 30.25 > 30.0 from (-16.1, 0.0)
            Vec2::new(100.0, -100.0),    // isolated far car
            Vec2::new(103.0, -96.0),     // dist^2 = 25.0 from (100, -100)
            Vec2::new(100.0, -94.0),     // dist^2 = 36.0 > 30.0 from (100, -100)
            Vec2::new(15.9, -0.1),       // cell (0, -1) south-east boundary
            Vec2::new(16.1, 0.1),        // cell (1, 0) diagonal (+1, +1) from (0, -1)
        ];
        let now: Vec<BumpCar> = positions
            .iter()
            .enumerate()
            .map(|(i, &pos)| BumpCar {
                id: i as Id,
                pos,
                heading: Vec2::X,
                speed: 10.0,
                lane: Some((0, true)),
                along: i as f32 * 2.0,
                slams_ready: false,
            })
            .collect();
        let mut expected = Vec::new();
        for i in 0..now.len() {
            for j in (i + 1)..now.len() {
                if now[i].pos.distance_squared(now[j].pos) <= BUMP_MAX_DIST_SQ {
                    expected.push((i, j));
                }
            }
        }
        let mut cells = Vec::new();
        let mut pairs = Vec::new();
        collect_bump_pairs(&now, &mut cells, &mut pairs);
        assert_eq!(pairs, expected);
        assert!(!pairs.is_empty());
    }

    #[test]
    fn drive_step_reuses_scratch_buffers_in_steady_state() {
        let mut w = World::small(7);
        w.rules.mishaps = 0.0;
        let bar = w.land.in_town(0, PlaceKind::Bar).next().unwrap();
        let spot = w.land.places[bar as usize].pos;
        w.advance(6 * HOUR + 45 * MINUTE);
        w.watch(Some((spot, 700.0)));
        for _ in 0..3600 {
            w.advance(1);
            if !w.street.cars.is_empty() {
                break;
            }
        }
        let initial_cars = w.street.cars.len();
        assert!(initial_cars > 0, "expected at least one watched car");

        // Warm up scratch buffers once.
        w.drive_step(STEP);
        let s = &w.street.scratch;
        assert!(s.places.capacity() >= initial_cars);
        assert!(s.lanes.capacity() >= initial_cars);
        assert!(s.ways.capacity() >= initial_cars);
        assert!(s.elsewhere.capacity() >= initial_cars);
        assert!(s.lane_order.capacity() >= initial_cars);
        assert!(s.node_order.capacity() >= initial_cars);
        assert!(s.now.capacity() >= initial_cars);
        assert!(s.bump_cells.capacity() >= initial_cars);

        let before = (
            (s.places.as_ptr(), s.places.capacity()),
            (s.lanes.as_ptr(), s.lanes.capacity()),
            (s.ways.as_ptr(), s.ways.capacity()),
            (s.elsewhere.as_ptr(), s.elsewhere.capacity()),
            (s.lane_order.as_ptr(), s.lane_order.capacity()),
            (s.node_order.as_ptr(), s.node_order.capacity()),
            (s.animals.as_ptr(), s.animals.capacity()),
            (s.now.as_ptr(), s.now.capacity()),
            (s.bump_cells.as_ptr(), s.bump_cells.capacity()),
        );

        // Subsequent drive_step ticks (car count non-increasing without take_over)
        // must reuse every scratch buffer in place with zero heap reallocations.
        for _ in 0..8 {
            w.drive_step(STEP);
        }

        let s = &w.street.scratch;
        let after = (
            (s.places.as_ptr(), s.places.capacity()),
            (s.lanes.as_ptr(), s.lanes.capacity()),
            (s.ways.as_ptr(), s.ways.capacity()),
            (s.elsewhere.as_ptr(), s.elsewhere.capacity()),
            (s.lane_order.as_ptr(), s.lane_order.capacity()),
            (s.node_order.as_ptr(), s.node_order.capacity()),
            (s.animals.as_ptr(), s.animals.capacity()),
            (s.now.as_ptr(), s.now.capacity()),
            (s.bump_cells.as_ptr(), s.bump_cells.capacity()),
        );
        assert_eq!(after, before, "steady-state drive_step reallocated scratch");
    }

    fn make_test_car(id: Id, road: u32, s: f32) -> Car {
        Car {
            id,
            driver: Driver::of(0.5, 0.5, 0.5, 0.5, 0.0, 0.0),
            legs: vec![Leg {
                road,
                s0: 0.0,
                s1: 100.0,
            }],
            leg: 0,
            s,
            speed: 5.0,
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
        }
    }

    #[test]
    fn bump_pairs_two_pointer_sweep_matches_quadratic_with_no_duplicates() {
        let mut rng = crate::living::rng::Rng::new(0x5eed_cafe);
        let mut now = Vec::with_capacity(320);
        for i in 0..320 {
            let x = rng.range(-48.0, 48.0);
            let y = rng.range(-48.0, 48.0);
            now.push(BumpCar {
                id: i as Id,
                pos: Vec2::new(x, y),
                heading: Vec2::X,
                speed: 8.0,
                lane: Some((0, true)),
                along: i as f32,
                slams_ready: false,
            });
        }
        // Dense cluster straddling cell boundaries (0, 16, 32) and negative axis.
        for k in 0..16 {
            let off = (k as f32 - 7.5) * 0.8;
            now.push(BumpCar {
                id: 1000 + k as Id,
                pos: Vec2::new(16.0 + off, off * 0.5),
                heading: Vec2::Y,
                speed: 6.0,
                lane: Some((1, false)),
                along: k as f32,
                slams_ready: false,
            });
        }
        let mut expected = Vec::new();
        for i in 0..now.len() {
            for j in (i + 1)..now.len() {
                if now[i].pos.distance_squared(now[j].pos) <= BUMP_MAX_DIST_SQ {
                    expected.push((i, j));
                }
            }
        }
        let mut cells = Vec::new();
        let mut pairs = Vec::new();
        collect_bump_pairs(&now, &mut cells, &mut pairs);
        assert_eq!(pairs, expected);
        assert!(pairs.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn place_of_index_stays_exact_across_push_swap_remove_drop_clear_and_external_retain() {
        let w = World::small(7);
        let road = 0;
        let mut s = Street::default();
        for i in 0..5_u32 {
            s.push_car(make_test_car(100 + i, road, 5.0 + i as f32 * 4.0));
        }
        let check = |st: &Street| {
            for c in &st.cars {
                assert_eq!(st.place_of(c.id, &w.land), Some(place(&w.land, c)));
            }
            assert_eq!(st.place_of(999, &w.land), None);
        };
        check(&s);

        let removed = s.swap_remove_car(1);
        assert_eq!(removed.id, 101);
        assert_eq!(s.place_of(101, &w.land), None);
        check(&s);

        s.drop(103);
        assert_eq!(s.place_of(103, &w.land), None);
        check(&s);

        // External direct mutation of `pub cars` must stay exact via fallback.
        s.cars.retain(|c| c.id != 100);
        assert_eq!(s.place_of(100, &w.land), None);
        check(&s);

        s.put(102, 7.5, 11.0);
        assert_eq!(s.cars.iter().find(|c| c.id == 102).unwrap().speed, 11.0);
        check(&s);

        let drained = s.clear_cars();
        assert_eq!(drained.len(), 2);
        assert!(s.cars.is_empty());
        assert!(s.car_index.is_empty());
        assert_eq!(s.place_of(102, &w.land), None);
    }

    #[test]
    fn x_range_slice_and_drive_step_are_deterministic() {
        let mut order: Vec<(f32, usize)> =
            vec![(-12.0, 2), (-1.5, 0), (0.0, 4), (4.5, 1), (10.0, 3)];
        order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        assert_eq!(
            x_range_slice(&order, 0.0, 4.5),
            &[(-1.5, 0), (0.0, 4), (4.5, 1)]
        );
        assert!(x_range_slice(&order, f32::NAN, 10.0).is_empty());
        assert!(x_range_slice(&order, f32::INFINITY, 10.0).is_empty());

        let run = || {
            let mut w = World::small(7);
            w.rules.mishaps = 0.0;
            let bar = w.land.in_town(0, PlaceKind::Bar).next().unwrap();
            let spot = w.land.places[bar as usize].pos;
            w.watch(Some((spot, 700.0)));
            w.advance(7 * HOUR);
            for _ in 0..1800 {
                w.advance(1);
                if !w.street.cars.is_empty() {
                    break;
                }
            }
            for _ in 0..12 {
                w.drive_step(STEP);
            }
            w.street
                .cars
                .iter()
                .map(|c| (c.id, c.leg, c.s.to_bits(), c.speed.to_bits(), c.side.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(run(), run());
    }
}
