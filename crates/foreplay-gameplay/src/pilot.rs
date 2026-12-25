//! Finding a way on foot, and walking it with the whole body.
//!
//! [`Route::find`] looks for the quickest way over any [`WorldQuery`]: round
//! walls, over low ones, up high ones, down ledges, across gaps and through
//! water. Every leg knows its [`Move`], its time and the stamina it takes, so a
//! tired body goes round what a fresh one climbs.
//!
//! [`Pilot`] then works the hero's own controls ([`AvatarInput`]). Whoever it
//! steers runs, vaults, climbs, leaps, rolls and swims by the rules the player
//! has. Who wants to go where, and why, is somebody else's business.

use crate::avatar::{Avatar, AvatarInput};
use crate::math::xz;
use crate::{AvatarMode, WorldQuery};
use bevy_math::{Vec2, Vec3};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// How a leg of the way is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    Run,
    /// Over something up to the chest.
    Vault,
    Climb,
    Drop,
    /// Across a gap.
    Leap,
    Swim,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leg {
    pub from: Vec3,
    pub to: Vec3,
    pub by: Move,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Route {
    pub legs: Vec<Leg>,
    /// Seconds at a jog.
    pub time: f32,
    /// Stamina the moves take, from 0 to 1.
    pub effort: f32,
    /// False when it only gets closer.
    pub whole: bool,
}

/// Grid the search walks on, metres.
const CELL: f32 = 1.0;
/// What a foot steps up without a move.
const STEP: f32 = 0.45;
const VAULT: f32 = 1.3;
const CLIMB: f32 = 7.0;
const DROP: f32 = 7.0;
const JOG: f32 = 4.2;
/// Water deeper than this is swum.
const DEEP: f32 = 1.35;
/// Feet under the surface when swimming.
const FLOAT: f32 = 1.42;
/// Places a search looks at before it settles for the nearest it has come.
const SEARCH: usize = 3500;
/// Places a [`Pilot`] looks at in one tick. A long search goes on in the next ones, so that
/// nobody's thinking holds up a frame.
const PER_TICK: usize = 60;

/// Stamina for climbing `rise` metres.
#[must_use]
pub fn climb_effort(rise: f32) -> f32 {
    0.1 + rise / 2.2 * 0.15
}

type Key = (i32, i32, i32);

fn key(p: Vec3) -> Key {
    ((p.x / CELL).round() as i32, (p.z / CELL).round() as i32, (p.y * 2.0).round() as i32)
}

struct Eye<'a> {
    world: &'a dyn WorldQuery,
    t: f32,
}

/// What is found at a spot when coming from height `y`.
#[derive(Clone, Copy)]
enum Spot {
    /// Feet here.
    Land(f32),
    /// Floating, feet here.
    Water(f32),
    Shut,
}

impl Eye<'_> {
    fn spot(&self, q: Vec2, y: f32) -> Spot {
        let g = self.world.ground_below(Vec3::new(q.x, y + STEP, q.y));
        if g > y + STEP + 0.05 {
            return Spot::Shut;
        }
        if let Some(level) = self.world.calm_water(Vec3::new(q.x, g.max(y - 1.0) + 0.9, q.y), self.t)
            && level - g >= DEEP
        {
            return Spot::Water(level - FLOAT);
        }
        if self.world.blocked(Vec3::new(q.x, g + STEP, q.y), 0.36) {
            return Spot::Shut;
        }
        Spot::Land(g)
    }

    /// Too steep to walk up.
    fn steep(&self, q: Vec2, y: f32) -> bool {
        (self.world.height(q.x, q.y) - y).abs() < 0.1 && self.world.normal(q.x, q.y).y < 0.68
    }

    /// Feet at the end when `a` to `b` can simply be walked.
    fn walk(&self, a: Vec3, b: Vec2) -> Option<f32> {
        let d = b - xz(a);
        let n = (d.length() / 0.4).ceil().max(1.0) as usize;
        let mut y = a.y;
        for k in 1..=n {
            let q = xz(a) + d * (k as f32 / n as f32);
            match self.spot(q, y) {
                Spot::Land(g) if g > y - STEP - 0.05 && !(g > y + 0.05 && self.steep(q, g)) => y = g,
                _ => return None,
            }
        }
        Some(y)
    }

    fn swims(&self, a: Vec3, b: Vec2) -> bool {
        let d = b - xz(a);
        let n = (d.length() / 0.5).ceil().max(1.0) as usize;
        (1..=n).all(|k| matches!(self.spot(xz(a) + d * (k as f32 / n as f32), a.y), Spot::Water(_)))
    }

    /// Everything one move from `p` reaches: where, how, seconds and effort.
    fn moves(&self, p: Vec3, wet: bool, out: &mut Vec<(Vec3, bool, Move, f32, f32)>) {
        let home = Vec2::new((p.x / CELL).round(), (p.z / CELL).round());
        for k in 0..8 {
            const DIRS: [(i32, i32); 8] = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)];
            let step = Vec2::new(DIRS[k].0 as f32, DIRS[k].1 as f32);
            let q = (home + step) * CELL;
            let gap = q.distance(xz(p));
            let at = |y: f32| Vec3::new(q.x, y, q.y);
            // Water carries the feet a little higher.
            let spot = self.spot(q, p.y + if wet { 0.15 } else { 0.0 });
            if wet {
                let top = self.world.ground_below(Vec3::new(q.x, p.y + FLOAT + 1.2, q.y));
                match spot {
                    Spot::Water(y) => out.push((at(y), true, Move::Swim, gap / 1.5, 0.0)),
                    Spot::Land(g) => out.push((at(g), false, Move::Swim, gap / 1.5, 0.0)),
                    // Out over the edge of a pool or a pier.
                    Spot::Shut if k < 4 && top > p.y + FLOAT - 0.25 && !self.world.blocked(Vec3::new(q.x, top + STEP, q.y), 0.36) => out.push((at(top), false, Move::Vault, 1.2, 0.0)),
                    Spot::Shut => {}
                }
                continue;
            }
            // In from a bank.
            if let Spot::Water(y) = spot
                && self.walk(p, xz(p).lerp(q, 0.4)).is_some()
            {
                out.push((at(y), true, Move::Swim, gap / 1.5, 0.0));
            }
            if let Some(y) = self.walk(p, q) {
                out.push((at(y), false, Move::Run, gap / JOG, 0.0));
                continue;
            }
            if k >= 4 {
                // Moves go straight at things.
                continue;
            }
            let dir = step;
            // What stands in the way, and how high it is.
            let wall = (1..=5).map(|i| xz(p).lerp(q, i as f32 / 5.0)).find(|&b| self.world.solid(Vec3::new(b.x, p.y + STEP + 0.06, b.y)));
            if let Some(b) = wall {
                // Far enough in to be past the edge.
                let b = b + dir * 0.06;
                let top = |reach: f32| Some(self.world.ground_below(Vec3::new(b.x, p.y + reach, b.y))).filter(|t| *t > p.y + STEP);
                let Some(t) = top(VAULT).or_else(|| top(CLIMB)) else { continue };
                let rise = t - p.y;
                if self.world.blocked(Vec3::new(b.x, t + 0.1, b.y), 0.3) || self.world.solid(Vec3::new(p.x, t + 1.0, p.z)) {
                    continue;
                }
                let (by, time, effort) = if rise <= VAULT { (Move::Vault, 0.7, 0.0) } else { (Move::Climb, rise / 2.2 + 0.9, climb_effort(rise)) };
                // On top, or straight down the other side of something thin.
                match self.spot(q, t) {
                    Spot::Land(y) if t - y <= DROP => out.push((at(y), false, by, time + (t - y).max(0.0) * 0.2, effort)),
                    Spot::Water(y) => out.push((at(y), true, by, time + 0.5, effort)),
                    _ => {}
                }
                continue;
            }
            if let Spot::Land(y) = spot
                && y < p.y - STEP
            {
                let fall = p.y - y;
                if fall <= DROP {
                    // Nobody likes a long fall.
                    out.push((at(y), false, Move::Drop, 0.4 + fall * 0.15 + (fall - 3.0).max(0.0) * 3.0, 0.0));
                }
            }
            if matches!(spot, Spot::Water(_)) || matches!(spot, Spot::Land(y) if y < p.y - 1.0) {
                for far in [2.0, 3.0] {
                    let q = (home + dir * far) * CELL;
                    let clear = (1..=6).all(|i| {
                        let m = xz(p).lerp(q, i as f32 / 6.0);
                        !self.world.blocked(Vec3::new(m.x, p.y + 0.6, m.y), 0.36)
                    });
                    if let Spot::Land(y) = self.spot(q, p.y)
                        && clear
                        && y > p.y - 1.5
                    {
                        out.push((Vec3::new(q.x, y, q.y), false, Move::Leap, 0.35 + far / 7.0, 0.12));
                        break;
                    }
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
struct Seen {
    at: Vec3,
    wet: bool,
    from: Option<Key>,
    by: Move,
    cost: f32,
    time: f32,
    effort: f32,
    done: bool,
}

/// A search for a [`Route`] that can stop and go on later.
#[derive(Clone, Debug)]
struct Search {
    to: Vec3,
    stamina: f32,
    shun: Vec<Vec3>,
    t: f32,
    seen: HashMap<Key, Seen>,
    open: BinaryHeap<(Reverse<u32>, Key)>,
    /// The nearest place so far.
    best: (f32, Key),
    looked: usize,
    whole: bool,
}

fn guess(p: Vec3, to: Vec3) -> f32 {
    p.distance(to) / JOG * 1.1
}

fn order(f: f32) -> Reverse<u32> {
    Reverse((f * 1000.0) as u32)
}

impl Search {
    fn new(world: &dyn WorldQuery, from: Vec3, to: Vec3, stamina: f32, shun: &[Vec3], t: f32) -> Result<Self, Route> {
        let eye = Eye { world, t };
        let wet = matches!(eye.spot(xz(from), from.y), Spot::Water(_));
        let straight = if wet { None } else { eye.walk(from, xz(to)).filter(|y| (y - to.y).abs() < 1.5) };
        if let (Some(y), true) = (straight, shun.is_empty()) {
            let to = to.with_y(y);
            return Err(Route { legs: vec![Leg { from, to, by: Move::Run }], time: from.distance(to) / JOG, effort: 0.0, whole: true });
        }
        let start = key(from);
        let first = guess(from, to);
        Ok(Self {
            to,
            stamina,
            shun: shun.to_vec(),
            t,
            seen: HashMap::from([(start, Seen { at: from, wet, from: None, by: Move::Run, cost: 0.0, time: 0.0, effort: 0.0, done: false })]),
            open: BinaryHeap::from([(order(first), start)]),
            best: (first, start),
            looked: 0,
            whole: false,
        })
    }

    /// Looks at up to `places` more of them. True when it is over.
    fn go_on(&mut self, world: &dyn WorldQuery, places: usize) -> bool {
        let eye = Eye { world, t: self.t };
        let to = self.to;
        // Being tired makes every effort dearer.
        let price = 2.0 + 14.0 * (1.0 - self.stamina.clamp(0.0, 1.0)).powi(2);
        let until = self.looked.saturating_add(places);
        let mut next = Vec::new();
        while self.looked < until {
            let Some((_, k)) = self.open.pop() else { return true };
            let s = self.seen.get_mut(&k).expect("opened");
            if std::mem::replace(&mut s.done, true) {
                continue;
            }
            let (at, wet, cost, time, effort) = (s.at, s.wet, s.cost, s.time, s.effort);
            let left = guess(at, to);
            if left < self.best.0 {
                self.best = (left, k);
            }
            if xz(at).distance(xz(to)) < CELL * 0.8 && (at.y - to.y).abs() < 1.6 {
                (self.best, self.whole) = ((0.0, k), true);
                return true;
            }
            self.looked += 1;
            if self.looked > SEARCH {
                return true;
            }
            next.clear();
            eye.moves(at, wet, &mut next);
            for &(q, wet, by, sec, eff) in &next {
                if eff > 0.0 && eff > self.stamina - 0.03 {
                    continue;
                }
                let bad = self.shun.iter().any(|s| s.distance_squared(q) < 0.6);
                let c = cost + sec + eff * price + if bad { 25.0 } else { 0.0 };
                let kq = key(q);
                if self.seen.get(&kq).is_some_and(|o| o.cost <= c) {
                    continue;
                }
                self.seen.insert(kq, Seen { at: q, wet, from: Some(k), by, cost: c, time: time + sec, effort: effort + eff, done: false });
                self.open.push((order(c + guess(q, to)), kq));
            }
        }
        false
    }

    fn route(&self, world: &dyn WorldQuery) -> Route {
        let end = &self.seen[&self.best.1];
        let mut legs = Vec::new();
        let mut k = self.best.1;
        while let Some(from) = self.seen[&k].from {
            legs.push(Leg { from: self.seen[&from].at, to: self.seen[&k].at, by: self.seen[&k].by });
            k = from;
        }
        legs.reverse();
        if self.whole
            && let Some(l) = legs.last_mut()
            && l.by == Move::Run
        {
            (l.to.x, l.to.z) = (self.to.x, self.to.z);
        }
        Route { legs: pull(&Eye { world, t: self.t }, legs), time: end.time, effort: end.effort, whole: self.whole }
    }
}

impl Route {
    /// The best way from `from` to `to` for a body with this much `stamina`
    /// (0 to 1). `shun` holds spots where it got stuck before.
    #[must_use]
    pub fn find(world: &dyn WorldQuery, from: Vec3, to: Vec3, stamina: f32, shun: &[Vec3], t: f32) -> Self {
        match Search::new(world, from, to, stamina, shun, t) {
            Ok(mut s) => {
                while !s.go_on(world, SEARCH) {}
                s.route(world)
            }
            Err(straight) => straight,
        }
    }

    pub fn has(&self, by: Move) -> bool {
        self.legs.iter().any(|l| l.by == by)
    }
}

/// Cuts the corners the grid made.
fn pull(eye: &Eye, legs: Vec<Leg>) -> Vec<Leg> {
    let mut out: Vec<Leg> = Vec::with_capacity(legs.len());
    for l in legs {
        if let Some(p) = out.last_mut()
            && p.by == l.by
            && match l.by {
                Move::Run => eye.walk(p.from, xz(l.to)).is_some_and(|y| (y - l.to.y).abs() < 0.5),
                Move::Swim => eye.swims(p.from, xz(l.to)),
                _ => false,
            }
        {
            p.to = l.to;
            continue;
        }
        out.push(l);
    }
    out
}

/// What the mind asks of the body.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Want {
    pub go: Option<Vec3>,
    /// Metres a second on foot. Above a jog it sprints, while breath lasts.
    pub speed: f32,
    /// Which way to walk to get past others, instead of straight at the next
    /// corner. Only counts while running freely.
    pub around: Option<Vec2>,
    pub crouch: bool,
    /// Roll this way now.
    pub roll: Option<Vec2>,
    /// Stamina it means to keep for later, from 0 to 1.
    pub spare: f32,
    pub aim_pitch: f32,
}

/// Steers one [`Avatar`] along a [`Route`].
#[derive(Clone, Debug, Default)]
pub struct Pilot {
    route: Route,
    /// The way it is still looking for; until then it keeps to the old one.
    search: Option<Search>,
    /// Searches in a row that found no way all the way.
    failed: u32,
    at: usize,
    goal: Option<Vec3>,
    planned: f32,
    /// Closest it came to the end of this leg, and when.
    near: (f32, f32),
    shun: Vec<Vec3>,
    winded: bool,
    jump: bool,
    roll: bool,
}

impl Pilot {
    /// The leg it is on.
    #[must_use]
    pub fn leg(&self) -> Option<&Leg> {
        self.route.legs.get(self.at)
    }

    #[must_use]
    pub fn route(&self) -> &Route {
        &self.route
    }

    /// Forgets the way, after being put somewhere else.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// The controls for this tick.
    pub fn drive(&mut self, a: &Avatar, world: &dyn WorldQuery, want: &Want, t: f32) -> AvatarInput {
        let mut out = AvatarInput { aim_pitch: want.aim_pitch, crouch: want.crouch, ..AvatarInput::default() };
        let (was_jump, was_roll) = (std::mem::take(&mut self.jump), std::mem::take(&mut self.roll));
        if let Some(dir) = want.roll
            && !was_roll
            && a.grounded
            && a.mode != AvatarMode::Roll
        {
            (out.mv, out.dodge, self.roll) = (dir, true, true);
            return out;
        }
        self.winded = a.stamina < want.spare + if self.winded { 0.15 } else { 0.0 };
        let Some(go) = want.go else {
            (self.goal, self.at, self.search) = (None, self.route.legs.len(), None);
            self.shun.clear();
            // Nobody stays hanging on a wall.
            out.crouch |= a.mode == AvatarMode::Climb && !was_jump;
            self.jump = out.crouch && a.mode == AvatarMode::Climb;
            return out;
        };
        let feet = a.grounded || matches!(a.mode, AvatarMode::Swim | AvatarMode::Dive);
        if feet && a.mode != AvatarMode::Roll {
            self.keep_planned(a, world, go, t);
        }
        let Some(leg) = self.leg().copied() else { return out };
        let to = xz(leg.to) - xz(a.pos);
        let ahead = to.try_normalize().unwrap_or(a.fwd2());
        let line = (xz(leg.to) - xz(leg.from)).try_normalize().unwrap_or(ahead);
        let jog = a.tuning.walk;
        let sprint = want.speed > jog + 0.1 && !self.winded;
        let pace = (want.speed / jog).clamp(0.0, 1.0);
        match leg.by {
            Move::Run | Move::Swim | Move::Drop => {
                let last = self.at + 1 == self.route.legs.len();
                let ease = if last { (to.length() / 0.6).min(1.0) } else { 1.0 };
                let free = leg.by == Move::Run && a.mode != AvatarMode::Swim;
                let dir = want.around.filter(|_| free).and_then(Vec2::try_normalize).unwrap_or(if leg.by == Move::Drop { line } else { ahead });
                out.mv = dir * ease * if free { pace } else { pace.max(0.6) };
                out.sprint = sprint;
            }
            Move::Vault | Move::Climb => {
                out.crouch = false;
                // Square to it, at the place chosen.
                let off = xz(leg.from) - xz(a.pos);
                let side = off - line * off.dot(line);
                let up = a.mode == AvatarMode::Climb;
                out.mv = if up || !a.grounded { line } else { (line + side * 2.0).normalize_or(line) };
                out.sprint = sprint && leg.by == Move::Vault;
                let edge = a.mode == AvatarMode::Swim && {
                    let p = xz(a.pos) + line * (a.tuning.radius + 0.5);
                    world.ground_below(Vec3::new(p.x, a.pos.y + FLOAT + 1.2, p.y)) > a.pos.y + FLOAT - 0.28
                };
                let ready = edge || a.grounded && (a.ledge_ahead(world, line, 0.4).is_some() || a.wall_ahead(world, line));
                if (ready || a.hanging()) && !was_jump {
                    (out.jump, self.jump) = (true, true);
                } else if a.mode == AvatarMode::Air {
                    // Holding on is what catches the wall.
                    out.jump = true;
                }
            }
            Move::Leap => {
                (out.mv, out.sprint, out.crouch) = (ahead, true, false);
                let edge = xz(a.pos) + ahead * 0.45;
                let open = world.ground_below(Vec3::new(edge.x, a.pos.y + 0.1, edge.y)) < a.pos.y - 0.5;
                if a.grounded && open && !was_jump {
                    (out.jump, self.jump) = (true, true);
                } else if !a.grounded {
                    out.jump = a.vel.y > 0.0;
                }
            }
        }
        // Rolls a hard landing off.
        if !a.grounded && a.mode == AvatarMode::Air && a.vel.y < -8.0 {
            out.crouch = a.pos.y - world.ground_below(a.pos) < -a.vel.y * 0.15;
        }
        out
    }

    fn keep_planned(&mut self, a: &Avatar, world: &dyn WorldQuery, go: Vec3, t: f32) {
        // Past the legs that are done.
        while let Some(leg) = self.leg() {
            let gap = xz(leg.to).distance(xz(a.pos));
            let level = (a.pos.y - leg.to.y).abs() < 0.8;
            let last = self.at + 1 == self.route.legs.len();
            let done = match leg.by {
                Move::Run => gap < if last { 0.15 } else { 0.5 },
                Move::Swim => gap < 0.7,
                _ => level && (gap < 0.7 || (xz(a.pos) - xz(leg.to)).dot(xz(leg.to) - xz(leg.from)) > 0.0),
            };
            if !done {
                break;
            }
            self.at += 1;
            self.near = (f32::MAX, t);
        }
        let far = a.pos.distance(go);
        let moved = self.goal.is_none_or(|g| g.distance(go) > 0.6 + far * 0.08);
        if let Some(leg) = self.leg() {
            let gap = leg.to.distance(a.pos);
            if gap < self.near.0 - 0.15 {
                self.near = (gap, t);
            }
        }
        let looking = self.search.is_some();
        let stuck = !looking && self.leg().is_some() && t - self.near.1 > 1.5;
        if stuck && let Some(leg) = self.leg().copied() {
            if self.shun.len() > 7 {
                self.shun.remove(0);
            }
            // The cell it could not get through: one step on from here.
            let on = (xz(leg.to) - xz(a.pos)).clamp_length_max(CELL);
            let c = if leg.by == Move::Run { a.pos + Vec3::new(on.x, 0.0, on.y) } else { leg.to };
            self.shun.push(Vec3::new((c.x / CELL).round() * CELL, c.y, (c.z / CELL).round() * CELL));
        }
        let ended = self.leg().is_none() && far > 0.6 && t - self.planned > 1.0;
        let old = t - self.planned > 4.0 && self.leg().is_some_and(|l| l.by == Move::Run);
        // Where there is no way it does not try again and again.
        let rest = if self.failed == 0 { 0.25 } else { (0.5 * self.failed as f32).min(3.0) };
        let rested = t - self.planned > rest;
        if !looking && (stuck || self.goal.is_none() || rested && (moved || ended || old)) {
            if self.goal.is_none_or(|g| g.distance(go) > 6.0) {
                self.shun.clear();
            }
            (self.goal, self.planned) = (Some(go), t);
            match Search::new(world, a.pos, go, a.stamina, &self.shun, t) {
                Ok(s) => self.search = Some(s),
                Err(straight) => self.take(straight, t),
            }
        }
        if let Some(s) = &mut self.search
            && s.go_on(world, PER_TICK)
        {
            let route = s.route(world);
            self.search = None;
            self.take(route, t);
        }
    }

    fn take(&mut self, route: Route, t: f32) {
        self.failed = if route.whole { 0 } else { self.failed + 1 };
        (self.route, self.at, self.near) = (route, 0, (f32::MAX, t));
    }
}
