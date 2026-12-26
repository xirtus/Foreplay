//! A city of any size, made of neighborhoods.
//!
//! Every quarter is a [`World`] of its own: its people know each other, work and
//! shop there, and nobody has to look through a whole city to find a friend. So
//! quarters can live side by side on all cores of the machine.
//!
//! What joins them is people. Once a week those who are afraid, short or out of
//! work look round for something better, first in their own quarter and then in
//! others, and take their family, their savings and their skills along.
//!
//! Quarters near the player are open and live with the clock. The others are
//! folded up ([`World::fold`]) and take their days one after another, never more
//! than two days behind. Whoever comes near finds them up to date, with
//! everything that happened in between, for nothing is made up afterwards.

use crate::inner::Feels;
use crate::living::land::{Land, quarter_name};
use crate::living::life::*;
use crate::living::love::Kid;
use crate::living::makeup::MadeUp;
use crate::living::moving::Push;
use crate::living::plan::Cut;
use crate::living::rng::Rng;
use crate::living::story::What;
use crate::living::world::{Purse, World};
use bevy_math::Vec2;
use std::sync::Arc;

/// What is known of a quarter elsewhere in the city.
#[derive(Clone, Copy, Debug, Default)]
pub struct Report {
    /// What homes cost there, as a multiple of the usual.
    pub worth: f32,
    /// How bad a name it has, from 0 to 1.
    pub rough: f32,
    /// What a free room costs for a week, in cents, and how many there are.
    pub rent: i64,
    pub rooms: u32,
    /// Posts nobody has, and people who look for one.
    pub posts: u32,
    pub idle: u32,
    pub people: u32,
}

/// The city as one quarter sees it.
#[derive(Clone, Debug)]
pub struct View {
    pub here: u32,
    pub all: Arc<Vec<Report>>,
}

/// Somebody who leaves one quarter for another.
#[derive(Clone, Debug)]
struct Mover {
    name: String,
    person: Person,
}

/// People who move together, and why.
#[derive(Clone, Debug)]
pub struct Household {
    pub to: u32,
    from: u32,
    push: Push,
    movers: Vec<Mover>,
    kids: Vec<Kid>,
}

impl World {
    /// What others hear of this quarter.
    pub fn quarter_report(&self) -> Report {
        let mut r = Report {
            worth: self.land.towns[0].worth,
            rough: self.rough_town(0),
            ..Report::default()
        };
        let roofs = self.roofs();
        let mut rents = 0;
        for h in self.land.in_town(0, crate::living::land::PlaceKind::Home) {
            let Some(e) = self.estate(h) else { continue };
            let free = usize::from(e.rooms).saturating_sub(roofs.get(&h).copied().unwrap_or(0));
            r.rooms += free as u32;
            rents += e.rent * free as i64;
        }
        r.rent = rents / i64::from(r.rooms.max(1));
        r.posts = self.jobs.iter().filter(|j| j.holder.is_none()).count() as u32;
        for id in 0..self.beings.len() as Id {
            if self.is_person(id) && self.beings[id as usize].alive {
                let p = self.who(id);
                r.people += 1;
                r.idle += u32::from(p.can_work() && p.job.is_none());
            }
        }
        r
    }

    /// Looks for another quarter, and goes if there is a better one.
    pub(crate) fn leaves_for(&mut self, id: Id, push: Push) -> bool {
        let Some(view) = self.city.clone() else {
            return false;
        };
        let mine = view.all[view.here as usize];
        let has = self.who(id).money;
        let nerves = 1.3 - self.who(id).nature.bold;
        let good = |r: &Report| {
            let work = (r.posts as f32 - r.idle as f32 * 0.5) / r.people.max(1) as f32;
            let safe = -r.rough * nerves * if push == Push::Rough { 2.0 } else { 0.6 };
            let cost = r.rent as f32 / 14_000.0 * if push == Push::Dear { 1.0 } else { 0.3 };
            let fine = r.worth * if push == Push::Up { 1.5 } else { 0.0 };
            let needs = if push == Push::Idle { 8.0 } else { 5.0 };
            safe - cost + fine + work.clamp(-0.3, 0.1) * needs
        };
        // Nobody knows a whole city. They have heard of a few places.
        let heard = (0..8).map(|_| self.rng.below(view.all.len()) as u32);
        let best = heard
            .filter(|&q| q != view.here)
            .filter(|&q| {
                let r = &view.all[q as usize];
                r.rooms > r.people / 40 && has > r.rent * 3 / 2
            })
            .max_by(|&a, &b| good(&view.all[a as usize]).total_cmp(&good(&view.all[b as usize])));
        let Some(to) = best.filter(|&q| good(&view.all[q as usize]) > good(&mine) + 0.15) else {
            return false;
        };
        self.move_out(id, to, push, view.here);
        true
    }

    fn move_out(&mut self, id: Id, to: u32, push: Push, from: u32) {
        let mate = self.with(id);
        let why = match (push, self.who(id).home) {
            (Push::Rough, Some(h)) => self.last_trouble(h),
            (Push::Idle, _) => self.beings[id as usize].threads.work,
            _ => self.beings[id as usize].threads.money,
        };
        let n = i64::from(to) * 4 + push as i64;
        let e = self.note(What::MovedAway, id, mate, self.who(id).home, why, n);
        let mut house = Household {
            to,
            from,
            push,
            movers: Vec::new(),
            kids: Vec::new(),
        };
        for x in [Some(id), mate].into_iter().flatten() {
            for k in &mut self.kids {
                if !k.gone && k.with == Some(x) {
                    house.kids.push(k.clone());
                    (k.gone, k.with) = (true, None);
                }
            }
            self.settle_work(x);
            house.movers.push(Mover {
                name: self.beings[x as usize].name.clone(),
                person: self.who(x).clone(),
            });
            let money = self.who(x).money;
            self.pay(Purse::Person(x), Purse::Outside, money);
            self.goes_away(x, e, mate.or(Some(id)));
        }
        self.leaving.push(house);
    }

    /// Takes somebody off everything here, for good.
    fn goes_away(&mut self, id: Id, e: u32, family: Option<Id>) {
        if let Some(j) = self.who_mut(id).job.take() {
            self.jobs[j as usize].holder = None;
        }
        for f in &mut self.firms {
            if f.boss == Some(id) {
                f.boss = None;
            }
        }
        for i in 0..self.folk.len() {
            let friend = |t: &&mut Tie| t.who == id && t.friends;
            if let Some(t) = self.folk[i].ties.iter_mut().find(friend) {
                t.because = e;
                self.folk[i].lonely = (self.folk[i].lonely + 0.3).min(1.0);
            }
        }
        if let Some(o) = self.partner(id).filter(|&o| Some(o) != family) {
            self.who_mut(o).heart.partner = None;
        }
        self.pass_on_pets(id, None);
        let at = self.beings[id as usize].at;
        if self.beings[id as usize].trip.take().is_some() {
            self.off_the_road(id);
        } else {
            self.land.places[at as usize].here.retain(|&o| o != id);
        }
        let p = self.who_mut(id);
        (p.home, p.car, p.heart.partner, p.heart.date) = (None, None, None, None);
        let b = &mut self.beings[id as usize];
        b.alive = false;
        b.stamp += 1;
    }

    /// A family from another quarter, with what they own and what they can.
    fn comes_in(&mut self, h: Household) {
        let mut ids = Vec::new();
        let n = i64::from(h.from) * 4 + h.push as i64;
        for m in h.movers {
            let id = self.person(0, None);
            self.beings[id as usize].name = m.name;
            // The money they were drawn with stays where it came from.
            let drawn = self.who(id).money;
            self.pay(Purse::Person(id), Purse::Outside, drawn);
            let was = m.person;
            let p = self.who_mut(id);
            // Who they are comes along. Whom and what they knew does not.
            (p.age, p.nature, p.skill, p.wheel) = (was.age, was.nature, was.skill, was.wheel);
            (p.pension, p.record, p.bills) = (was.pension, was.record, was.bills);
            (p.prone, p.cravings, p.values) = (was.prone, was.cravings, was.values);
            (p.strain, p.larder, p.heart) = (was.strain, 0, was.heart);
            for c in &mut p.cravings {
                c.because = 0;
            }
            (p.heart.partner, p.heart.date, p.heart.over) = (None, None, 0);
            p.car = was.car;
            self.pay(Purse::Outside, Purse::Person(id), was.money);
            ids.push(id);
        }
        let Some(&id) = ids.first() else { return };
        let mate = ids.get(1).copied();
        if let Some(o) = mate {
            self.who_mut(id).heart.partner = Some(o);
            self.who_mut(o).heart.partner = Some(id);
        }
        let home = self.free_room(id);
        let e = self.note(What::MovedHere, id, mate, home, 0, n);
        for &x in &ids {
            self.who_mut(x).home = home;
            if self.who(x).car.is_some() {
                self.who_mut(x).car = home.or(Some(self.beings[x as usize].at));
            }
            self.beings[x as usize].threads = Threads {
                money: e,
                work: e,
                home: e,
                ..Threads::default()
            };
        }
        for mut k in h.kids {
            (k.gone, k.with) = (false, Some(id));
            k.parents = [id, mate.unwrap_or(id)];
            self.kids.push(k);
        }
    }
}

#[derive(Debug)]
enum State {
    Open(Box<World>),
    Folded(Box<[u8]>),
}

/// One neighborhood of a [`City`].
#[derive(Debug)]
pub struct Quarter {
    pub name: String,
    /// The middle of it, and how far it reaches (m).
    pub centre: Vec2,
    pub size: f32,
    pub report: Report,
    /// How far it has lived.
    pub now: Time,
    state: State,
    arrives: Vec<Household>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    Walking,
    Driving,
    Standing,
    Lying,
}

/// Somebody out of doors near the player: see [`City::seen`].
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    pub quarter: u32,
    pub id: Id,
    pub soul: Soul,
    pub how: How,
    pub at: Vec2,
    /// The way it goes, zero for no way in particular.
    pub way: Vec2,
    /// The doors it came out of and will go in at.
    pub from: Vec2,
    pub to: Vec2,
    /// What shows on their face: see [`World::feels`].
    pub feels: Feels,
    /// The makeup on it if they are a woman, and if they are a man: see
    /// [`World::made_up`]. The game knows which, by the body it shows.
    pub made_up: [Option<MadeUp>; 2],
    /// Who they are, for how they show it; nothing for animals.
    pub nature: Nature5,
}

/// Where the quarters stand.
#[derive(Clone, Debug)]
enum Ground {
    /// Grown from the seed, with so many homes each.
    Grown { seed: u64, of: usize, homes: usize },
    /// Cut from a game's own map.
    Given(Arc<Vec<Land>>),
}

impl Ground {
    fn land(&self, i: usize) -> Land {
        match self {
            Self::Grown { seed, of, homes } => land(*seed, i, *of, *homes),
            Self::Given(all) => all[i].clone(),
        }
    }
}

/// The hour of the night at which people come and go between quarters.
const NIGHT: Time = 4 * HOUR + 30 * MINUTE;

/// A city of quarters.
#[derive(Debug)]
pub struct City {
    pub seed: u64,
    pub now: Time,
    /// The part of a second that a game's picture is ahead of `now`.
    rest: f32,
    ground: Ground,
    pub quarters: Vec<Quarter>,
    /// Where the player is, and how far round it everything is open.
    near: Option<(Vec2, f32)>,
    pub rules: crate::living::world::Rules,
    view: Arc<Vec<Report>>,
    /// Households that went from one quarter to another so far.
    pub moves: u64,
    /// Cores to use. 0 is as many as there are.
    pub cores: usize,
}

/// Quarter `i` of a city lies on a spiral round the middle, so that any number of
/// them makes a round town.
fn spiral(i: usize) -> (i32, i32) {
    let (mut x, mut y, mut dx, mut dy) = (0, 0, 1, 0);
    let (mut run, mut left, mut turns) = (1, 1, 0);
    for _ in 0..i {
        (x, y, left) = (x + dx, y + dy, left - 1);
        if left == 0 {
            (dx, dy, turns) = (-dy, dx, turns + 1);
            run += i32::from(turns % 2 == 0);
            left = run;
        }
    }
    (x, y)
}

/// The land of one quarter: the same again for the same numbers. Those on the edge
/// of the city have a farm, woods and water behind them.
fn land(seed: u64, i: usize, of: usize, homes: usize) -> Land {
    let (x, y) = spiral(i);
    let outer = of <= 9 || {
        let side = (of as f32).sqrt() / 2.0;
        x.abs().max(y.abs()) as f32 >= side - 1.0 && y <= 0
    };
    let span = Land::span(homes);
    let at = Vec2::new(x as f32, y as f32) * span - span * 0.5;
    let mut land = Land::quarter(seed, i, homes, at, outer);
    // Dear in the middle and cheaper towards the edge, but for a hill here and a
    // railway there.
    let far = (x as f32).hypot(y as f32) / ((of as f32).sqrt() * 0.5).max(1.0);
    let luck = Rng::new(seed ^ 0x3a1e ^ (i as u64) << 20).bell();
    land.towns[0].worth = (1.35 - 0.5 * far.min(1.4) + 1.2 * (luck - 0.5)).clamp(0.6, 1.9);
    land
}

/// Runs `work` over all of them, on several cores where there are any.
fn side_by_side<T: Send>(all: &mut [T], cores: usize, work: impl Fn(&mut T) + Sync) {
    let cores = match cores {
        _ if cfg!(target_arch = "wasm32") => 1,
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    };
    if cores < 2 || all.len() < 2 {
        all.iter_mut().for_each(work);
        return;
    }
    let share = all.len().div_ceil(cores);
    std::thread::scope(|s| {
        for part in all.chunks_mut(share) {
            s.spawn(|| part.iter_mut().for_each(&work));
        }
    });
}

impl City {
    /// `quarters` quarters with `homes` homes each. One of 150 homes has some 250
    /// people.
    pub fn new(seed: u64, quarters: usize, homes: usize) -> Self {
        let span = Land::span(homes);
        let ground = Ground::Grown {
            seed,
            of: quarters,
            homes,
        };
        Self::found(seed, quarters, ground, |i| {
            let (x, y) = spiral(i);
            let centre = Vec2::new(x as f32 * span.x, y as f32 * span.y);
            (quarter_name(i), centre, span.max_element() * 0.5)
        })
    }

    /// A city on a game's own map: see [`crate::living::plan::Plan::cut`].
    pub fn on(seed: u64, cuts: &[Cut]) -> Self {
        let lands: Vec<Land> = cuts.iter().map(|c| c.land.clone()).collect();
        Self::found(seed, cuts.len(), Ground::Given(Arc::new(lands)), |i| {
            let c = &cuts[i];
            (c.land.towns[0].name.clone(), c.centre, c.size)
        })
    }

    fn found(
        seed: u64,
        quarters: usize,
        ground: Ground,
        about: impl Fn(usize) -> (String, Vec2, f32) + Sync,
    ) -> Self {
        let rules = crate::living::world::Rules {
            keeps: Some(5),
            ..Default::default()
        };
        let mut all: Vec<(usize, Option<Quarter>)> = (0..quarters).map(|i| (i, None)).collect();
        side_by_side(&mut all, 0, |(i, q)| {
            let mut w = World::empty(ground.land(*i), seed ^ (*i as u64) << 32);
            w.rules = rules;
            w.found(0);
            let (name, centre, size) = about(*i);
            *q = Some(Quarter {
                name,
                centre,
                size,
                report: w.quarter_report(),
                now: 0,
                state: State::Folded(w.fold().into()),
                arrives: Vec::new(),
            });
        });
        let quarters: Vec<Quarter> = all.into_iter().filter_map(|q| q.1).collect();
        let view = Arc::new(quarters.iter().map(|q| q.report).collect());
        Self {
            seed,
            now: 0,
            rest: 0.0,
            ground,
            quarters,
            near: None,
            rules,
            view,
            moves: 0,
            cores: 0,
        }
    }

    pub fn people(&self) -> usize {
        self.quarters.iter().map(|q| q.report.people as usize).sum()
    }

    /// Bytes that the folded quarters take.
    pub fn bytes(&self) -> usize {
        self.quarters
            .iter()
            .map(|q| match &q.state {
                State::Folded(b) => b.len(),
                State::Open(_) => 0,
            })
            .sum()
    }

    /// Everything within `radius` of `centre` lives with the clock from now on, and
    /// can be reached with [`City::open`]. The rest is folded up.
    pub fn watch(&mut self, near: Option<(Vec2, f32)>) {
        self.near = near;
        let now = self.now;
        let mut batch: Vec<usize> = Vec::new();
        for (i, q) in self.quarters.iter().enumerate() {
            if self.is_near(q) != matches!(q.state, State::Open(_)) {
                batch.push(i);
            }
        }
        self.live(&batch, |_| now);
        for q in &mut self.quarters {
            if let State::Open(w) = &mut q.state {
                w.watch(near);
            }
        }
    }

    /// For a game loop: any length of real frame, in game seconds.
    pub fn frame(&mut self, seconds: f32) {
        self.rest += seconds;
        let whole = self.rest.floor();
        self.rest -= whole;
        if whole > 0.0 {
            self.advance(whole as Time);
        }
        for q in &mut self.quarters {
            if let State::Open(w) = &mut q.state {
                w.rest = self.rest;
            }
        }
    }

    /// Everybody out of doors within `radius`, from the quarters that are open: what a
    /// game shows of them.
    pub fn seen(&self, centre: Vec2, radius: f32) -> Vec<Seen> {
        let mut out = Vec::new();
        for (i, q) in self.quarters.iter().enumerate() {
            let State::Open(w) = &q.state else { continue };
            for id in w.near(centre, radius) {
                let b = &w.beings[id as usize];
                let how = match &b.trip {
                    Some(t) => match t.mode {
                        Mode::Drive => How::Driving,
                        _ => How::Walking,
                    },
                    None if w.land.places[b.at as usize].kind.open_air() => match b.act {
                        Act::Sleep => How::Lying,
                        _ => How::Standing,
                    },
                    None => continue,
                };
                let (at, way) = w.spot(id);
                out.push(Seen {
                    quarter: i as u32,
                    id,
                    soul: b.soul,
                    how,
                    at,
                    way,
                    from: b.trip.as_ref().map_or(at, |t| t.from),
                    to: b.trip.as_ref().map_or(at, |t| t.to),
                    feels: w.feels(id),
                    made_up: [false, true].map(|man| w.made_up(id, man)),
                    nature: if w.is_person(id) {
                        w.who(id).nature
                    } else {
                        Nature5::default()
                    },
                });
            }
        }
        out
    }

    fn is_near(&self, q: &Quarter) -> bool {
        self.near.is_some_and(|(c, r)| {
            let d = (c - q.centre).abs() - Vec2::splat(q.size);
            d.max(Vec2::ZERO).length() <= r
        })
    }

    /// The quarter at work, while the player is near. Positions in it are places in
    /// the city.
    pub fn open(&mut self, quarter: usize) -> Option<&mut World> {
        match &mut self.quarters[quarter].state {
            State::Open(w) => Some(w),
            State::Folded(_) => None,
        }
    }

    /// A copy of any quarter as it was when it last lived, to read in.
    pub fn read(&self, quarter: usize) -> World {
        match &self.quarters[quarter].state {
            State::Open(w) => World::clone(w),
            State::Folded(b) => World::unfold(self.ground.land(quarter), b),
        }
    }

    /// Lives on for some seconds. Far quarters take turns: each lives a whole day at
    /// a time, once a day.
    pub fn advance(&mut self, seconds: Time) {
        let end = self.now + seconds;
        while self.now < end {
            let step = end.min((self.now / HOUR + 1) * HOUR);
            let n = self.quarters.len();
            let turn = |t: Time| (u64::from(t % DAY) * n as u64 / u64::from(DAY)) as usize;
            let first = turn(self.now);
            let last = if step.is_multiple_of(DAY) {
                n
            } else {
                turn(step)
            };
            // The last night: so far does a far quarter live when it is its turn.
            let today = step / DAY * DAY + NIGHT;
            let night = today.saturating_sub(if step < today { DAY } else { 0 });
            self.now = step;
            let batch: Vec<usize> = (0..n)
                .filter(|&i| self.is_near(&self.quarters[i]) || (first..last).contains(&i))
                .collect();
            let open: Vec<bool> = batch
                .iter()
                .map(|&i| self.is_near(&self.quarters[i]))
                .collect();
            let near = |i: usize| batch.binary_search(&i).is_ok_and(|k| open[k]);
            self.live(&batch, |i| if near(i) { step } else { night });
        }
    }

    /// Brings some quarters to a time, all at once, then lets people through.
    fn live(&mut self, batch: &[usize], until: impl Fn(usize) -> Time) {
        let view = Arc::clone(&self.view);
        let (of, ground) = (self.quarters.len(), self.ground.clone());
        let rules = self.rules;
        let near: Vec<bool> = self.quarters.iter().map(|q| self.is_near(q)).collect();
        let mut wanted = vec![None; of];
        for &i in batch {
            wanted[i] = Some(until(i));
        }
        let mut work: Vec<(usize, Time, &mut Quarter, Vec<Household>)> = self
            .quarters
            .iter_mut()
            .enumerate()
            .filter_map(|(i, q)| Some((i, wanted[i]?, q, Vec::new())))
            .collect();
        side_by_side(&mut work, self.cores, |(i, until, q, leaving)| {
            let blank = State::Folded(Box::default());
            let mut w = match std::mem::replace(&mut q.state, blank) {
                State::Open(w) => w,
                State::Folded(b) => Box::new(World::unfold(ground.land(*i), &b)),
            };
            w.rules = rules;
            w.city = Some(View {
                here: *i as u32,
                all: Arc::clone(&view),
            });
            for h in q.arrives.drain(..) {
                w.comes_in(h);
            }
            w.advance(until.saturating_sub(w.now));
            leaving.append(&mut w.leaving);
            q.now = w.now;
            q.state = if near[*i] {
                State::Open(w)
            } else {
                q.report = w.quarter_report();
                State::Folded(w.fold().into())
            };
        });
        let gone: Vec<Household> = work.into_iter().flat_map(|w| w.3).collect();
        self.moves += gone.len() as u64;
        for h in gone {
            self.quarters[h.to as usize].arrives.push(h);
        }
        if batch.len() * 4 > of || self.now.is_multiple_of(HOUR) {
            self.view = Arc::new(self.quarters.iter().map(|q| q.report).collect());
        }
    }

    /// Cents in the whole city and what it owes the rest of the country. It never
    /// changes, whoever moves where.
    pub fn all_money(&self) -> i64 {
        (0..self.quarters.len())
            .map(|i| self.read(i).all_money())
            .sum()
    }
}
