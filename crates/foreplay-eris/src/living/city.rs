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
use crate::living::fold::FoldScratch;
use crate::living::land::{Land, quarter_name};
use crate::living::life::*;
use crate::living::lod::{
    CausalDelta, CohortQuarterSummary, ConservationCheck, DeltaKind, MigrationRecord, NO_DELTA,
    PendingDelta, QuarterSnapshot, hydrate_cohort_world, make_bg_summary, mix64,
    set_world_total_money, step_bg_quarter, summarize_world, working_age,
};
use crate::living::love::Kid;
use crate::living::makeup::MadeUp;
use crate::living::moving::Push;
use crate::living::plan::Cut;
use crate::living::rng::Rng;
use crate::living::story::{EventId, What};
use crate::living::world::{AdvProfile, Purse, RouteTable, World};
use bevy_math::Vec2;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

thread_local! {
    static FOLD_SCRATCH: RefCell<FoldScratch> = RefCell::new(FoldScratch::default());
}

fn with_fold_scratch<R>(f: impl FnOnce(&mut FoldScratch) -> R) -> R {
    FOLD_SCRATCH.with(|cell| f(&mut cell.borrow_mut()))
}

#[derive(Clone, Copy, Debug, Default)]
struct CityProfile {
    quarters: u64,
    land_ns: u64,
    inflate_ns: u64,
    unfold_post_ns: u64,
    unpack_ns: u64,
    advance_ns: u64,
    report_ns: u64,
    pack_ns: u64,
    fold_post_ns: u64,
    deflate_ns: u64,
    plain_bytes: u64,
    folded_bytes: u64,
    adv: AdvProfile,
}

impl CityProfile {
    fn add(&mut self, o: Self) {
        self.quarters += o.quarters;
        self.land_ns += o.land_ns;
        self.inflate_ns += o.inflate_ns;
        self.unfold_post_ns += o.unfold_post_ns;
        self.unpack_ns += o.unpack_ns;
        self.advance_ns += o.advance_ns;
        self.report_ns += o.report_ns;
        self.pack_ns += o.pack_ns;
        self.fold_post_ns += o.fold_post_ns;
        self.deflate_ns += o.deflate_ns;
        self.plain_bytes += o.plain_bytes;
        self.folded_bytes += o.folded_bytes;
        self.adv.add(o.adv);
    }
}

fn profile_enabled() -> bool {
    if cfg!(target_arch = "wasm32") {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FP_CITY_PROFILE").is_some_and(|v| v != "0"))
}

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
    id: Id,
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
                id: x,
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
        self.pass_on(id, None, self.beings[id as usize].town);
        let at = self.beings[id as usize].at;
        if let Some(trip) = self.beings[id as usize].trip.take() {
            self.recycle_leg_buf(trip.legs);
            self.recycle_why_buf(trip.plan.why);
            self.travelling.retain(|&o| o != id);
            self.off_the_road(id);
        } else {
            self.land.places[at as usize].here.retain(|&o| o != id);
        }
        self.people.retain(|&o| o != id);
        let p = self.who_mut(id);
        (p.home, p.car, p.heart.partner, p.heart.date) = (None, None, None, None);
        let b = &mut self.beings[id as usize];
        b.alive = false;
        b.stamp += 1;
    }

    /// A family from another quarter, with what they own, what they can, and
    /// every relationship and personal history that remains valid here.
    fn comes_in(&mut self, h: Household) {
        use crate::living::trust::Pledge;
        let now = self.now;
        let now_f = f64::from(now);
        let mut movers = Vec::with_capacity(h.movers.len());
        let mut remap = Vec::with_capacity(h.movers.len());
        let n = i64::from(h.from) * 4 + h.push as i64;
        for m in h.movers {
            let id = self.person(0, None);
            self.beings[id as usize].name = m.name;
            remap.push((m.id, id));
            movers.push((id, m.person));
        }
        let map_id = |old: Id| remap.iter().find(|&&(o, _)| o == old).map(|&(_, n)| n);
        let ids: Vec<Id> = movers.iter().map(|&(id, _)| id).collect();
        for (id, was) in movers {
            // The money they were drawn with stays where it came from.
            let drawn = self.who(id).money;
            self.pay(Purse::Person(id), Purse::Outside, drawn);
            let p = self.who_mut(id);
            (p.age, p.nature, p.skill, p.wheel) = (was.age, was.nature, was.skill, was.wheel);
            (p.pension, p.record, p.bills) = (was.pension, was.record, was.bills);
            (p.prone, p.cravings, p.values) = (was.prone, was.cravings, was.values);
            (p.strain, p.larder, p.heart) = (was.strain, 0, was.heart);
            (p.drunk, p.grime, p.urge) = (was.drunk, was.grime, was.urge);
            (p.lonely, p.bored) = (was.lonely, was.bored);
            p.broke = was.broke.min(now);
            p.eased = was.eased.min(now);
            p.hosted = was.hosted.min(now);
            p.shut_in = if was.shut_in > now { was.shut_in } else { 0 };
            for c in &mut p.cravings {
                c.because = 0;
                c.last = c.last.min(now);
                c.quit = c.quit.min(now);
            }
            (p.heart.partner, p.heart.date, p.heart.over) = (None, None, 0);
            p.heart.since = p.heart.since.min(now);
            p.heart.sulked = p.heart.sulked.min(now);
            p.car = was.car;
            // Preserve ties to co-moving household members (remapped to new IDs).
            // External IDs cannot be kept in `p.ties` because they would alias
            // unrelated beings (or animals) in this quarter.
            p.ties = was
                .ties
                .into_iter()
                .filter_map(|mut t| {
                    t.who = map_id(t.who)?;
                    t.sore = 0;
                    t.because = 0;
                    t.met = t.met.min(now);
                    t.fought = t.fought.min(now);
                    Some(t)
                })
                .collect();
            p.sync_tie_cache();
            p.parents = was
                .parents
                .and_then(|[a, b]| Some([map_id(a)?, map_id(b)?]));
            // Bodily injuries carry no quarter-local IDs; clear old event link.
            p.injuries = was
                .injuries
                .into_iter()
                .map(|mut i| {
                    i.event = 0;
                    i.since = i.since.min(now);
                    i
                })
                .collect();
            // Keep emotional memories (without stale chronicle EventIds); drop
            // negative marks because `it_comes_back` compares `events[0].who` (0).
            p.memories.list = was
                .memories
                .list
                .into_iter()
                .map(|mut m| {
                    m.event = 0;
                    m.when = m.when.min(now_f);
                    m
                })
                .collect();
            p.memories.marks = was
                .memories
                .marks
                .into_iter()
                .filter(|m| m.feel >= 0.0)
                .map(|mut m| {
                    m.event = 0;
                    m.when = m.when.min(now_f);
                    m.back = m.back.min(now_f);
                    m
                })
                .collect();
            p.invalidate_mood();
            // Keep payback vows between co-moving members; drop place-bound vows
            // (`Pledge::Meet`) and vows owed to people left behind.
            p.vows = was
                .vows
                .into_iter()
                .filter_map(|mut v| {
                    if !matches!(v.what, Pledge::PayBack) {
                        return None;
                    }
                    v.to = map_id(v.to)?;
                    v.said = 0;
                    Some(v)
                })
                .collect();
            // `hearsay`, `habits`, `circles`, and `secrets` carry old-quarter
            // EventIds, PlaceIds, or circle indices that are invalid here.
            self.pay(Purse::Outside, Purse::Person(id), was.money);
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
    /// Lossless resident cache in RAM when `City.resident` / `FP_ERIS_RESIDENT=1` is active.
    Resident(Box<World>),
    Folded(Box<[u8]>),
    /// Compact Tier-1 cohort summary for two-tier million-citizen cities.
    Cohort(CohortQuarterSummary),
}

#[derive(Debug)]
struct TwoTierLedger {
    /// Lossless folded `World` snapshots for visited-and-demoted quarters,
    /// keyed by quarter index, keeping cold million-citizen runs zero-overhead.
    snapshots: BTreeMap<usize, QuarterSnapshot>,
    delta_log: Vec<CausalDelta>,
    delta_prev: Vec<u32>,
    migrations: Vec<MigrationRecord>,
    /// Last-reconciled summary metadata for currently `State::Open` quarters.
    live_meta: BTreeMap<usize, CohortQuarterSummary>,
    /// Last-scanned chronicle `EventId` per `State::Open` quarter so newcomer
    /// (`What::CameToTown`) arrivals are tracked accurately even across `forget()`.
    live_event_cursor: BTreeMap<usize, EventId>,
    /// Quarters demoted mid-day (`w.now % DAY > 0`) whose next midnight crossing
    /// (`w.now / DAY + 1`) advances `day_stamp` without running a duplicate 24h Cohort step.
    partial_day_skip: BTreeMap<usize, u32>,
    initial_pop: u64,
    expected_pop: u64,
    expected_money_cents: i64,
    total_births: u64,
    total_newcomers: u64,
    total_deaths: u64,
    cohort_day: u32,
}

impl TwoTierLedger {
    #[inline]
    fn push_delta(&mut self, prev_head: u32, delta: CausalDelta) -> u32 {
        let idx = self.delta_log.len() as u32;
        self.delta_log.push(delta);
        self.delta_prev.push(prev_head);
        idx
    }

    fn deltas_since(&self, head: u32, since_head: u32) -> Vec<CausalDelta> {
        let mut out = Vec::new();
        let mut cur = head;
        while cur != NO_DELTA && cur != since_head {
            let idx = cur as usize;
            if let Some(&d) = self.delta_log.get(idx) {
                out.push(d);
                cur = self.delta_prev.get(idx).copied().unwrap_or(NO_DELTA);
            } else {
                break;
            }
        }
        out.reverse();
        out
    }

    fn record_pop_diff(&mut self, meta: &mut CohortQuarterSummary, diff: i128, newcomers: u64) {
        let nc = newcomers;
        if nc > 0 {
            self.total_newcomers = self.total_newcomers.saturating_add(nc);
            self.expected_pop = self.expected_pop.saturating_add(nc);
        }
        let nat_diff = diff - i128::from(nc);
        if nat_diff > 0 {
            let d = nat_diff as u64;
            meta.births_total = meta.births_total.saturating_add(d);
            self.total_births = self.total_births.saturating_add(d);
            self.expected_pop = self.expected_pop.saturating_add(d);
        } else if nat_diff < 0 {
            let d = (-nat_diff) as u64;
            meta.deaths_total = meta.deaths_total.saturating_add(d);
            self.total_deaths = self.total_deaths.saturating_add(d);
            self.expected_pop = self.expected_pop.saturating_sub(d);
        }
    }
}

fn world_last_event_id(w: &World) -> EventId {
    w.book.events.numbered().next_back().map_or(0, |(eid, _)| eid)
}

fn count_newcomers_since(w: &World, prev_cursor: EventId) -> u64 {
    w.book
        .events
        .numbered()
        .rev()
        .take_while(|&(eid, _)| eid > prev_cursor)
        .filter(|(_, ev)| ev.what == What::CameToTown)
        .count() as u64
}

fn queued_arrives_pop(arrives: &[Household]) -> u64 {
    arrives.iter().map(|h| h.movers.len() as u64).sum()
}

/// Joins every scoped worker handle and returns the first panic payload if any panicked,
/// ensuring all sibling threads complete before unwinding.
fn join_all_scoped<T>(
    handles: Vec<std::thread::ScopedJoinHandle<'_, T>>,
) -> Result<Vec<T>, Box<dyn std::any::Any + Send>> {
    let mut out = Vec::with_capacity(handles.len());
    let mut first_panic = None;
    for h in handles {
        match h.join() {
            Ok(val) => {
                if first_panic.is_none() {
                    out.push(val);
                }
            }
            Err(payload) => {
                if first_panic.is_none() {
                    first_panic = Some(payload);
                }
            }
        }
    }
    match first_panic {
        Some(payload) => Err(payload),
        None => Ok(out),
    }
}

fn step_cohort_slice(
    base: usize,
    slice: &mut [Quarter],
    target_day: u32,
    target_time: Time,
    homes: usize,
) -> (Vec<PendingDelta>, u64, u64) {
    let mut local_deltas = Vec::new();
    let mut wb = 0u64;
    let mut wd = 0u64;
    for (offset, q) in slice.iter_mut().enumerate() {
        let State::Cohort(s) = &mut q.state else {
            continue;
        };
        // Never rewind quarters already at or ahead of `target_day`.
        if s.day_stamp >= target_day {
            continue;
        }
        let b0 = s.births_total;
        let d0 = s.deaths_total;
        step_bg_quarter(base + offset, s, target_day, &mut local_deltas);
        wb = wb.saturating_add(s.births_total - b0);
        wd = wd.saturating_add(s.deaths_total - d0);
        q.now = q.now.max(target_time);
        q.report = cohort_report(s, q.report.worth, homes, queued_arrives_pop(&q.arrives));
    }
    (local_deltas, wb, wd)
}

fn cohort_report(s: &CohortQuarterSummary, worth: f32, homes: usize, queued_pop: u64) -> Report {
    let people = s.living.saturating_add(queued_pop).min(u64::from(u32::MAX)) as u32;
    let work_cap = working_age(&s.age_buckets);
    let idle = work_cap.saturating_sub(s.employed).min(u64::from(u32::MAX)) as u32;
    let posts = (s.living / 12).min(u64::from(u32::MAX)) as u32;
    let rooms = (homes as u32).saturating_sub(people / 3).max(1);
    Report {
        worth,
        rough: f32::from(s.rough_x1000) / 1000.0,
        rent: (13_000.0 * worth) as i64,
        rooms,
        posts,
        idle,
        people,
    }
}

fn world_living(w: &World) -> u64 {
    w.people
        .iter()
        .filter(|&&id| w.beings[id as usize].alive && w.is_person(id))
        .count() as u64
}

fn apply_world_accelerators(
    w: &mut World,
    turbo: bool,
    env_phase_wheel: bool,
    rumor_ring: bool,
    routine_macros: bool,
    far_wildlife_lod: bool,
) {
    if turbo {
        w.enable_turbo();
    } else if env_phase_wheel {
        w.enable_phase_wheel();
    }
    if rumor_ring {
        w.enable_rumor_ring();
    }
    if routine_macros {
        w.enable_routine_macros();
    }
    if far_wildlife_lod {
        w.enable_far_wildlife_lod();
    }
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
    /// True after `City::open` exposed `&mut World` (and its `pub land`), so
    /// folding must not return a potentially user-mutated `Land` into `inner_pool`.
    dirty_land: bool,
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
    /// Grown from the seed, with so many homes each. Inner quarters reuse up to
    /// 24 static templates (`t % lcm(6, 8)`) with precomputed Dijkstra tables;
    /// outer quarters share one precomputed road-way template.
    Grown {
        seed: u64,
        of: usize,
        homes: usize,
        inner: Arc<Vec<Land>>,
        inner_pool: Arc<Vec<Mutex<Vec<Land>>>>,
        inner_routes: Arc<Vec<Option<Arc<RouteTable>>>>,
        outer: Option<Arc<Land>>,
        outer_route: Option<Arc<RouteTable>>,
    },
    /// Cut from a game's own map.
    Given(Arc<Vec<Land>>),
}

impl Ground {
    fn is_outer_quarter(&self, i: usize) -> bool {
        match self {
            Self::Grown { of, .. } => is_outer(i, *of),
            Self::Given(_) => false,
        }
    }

    fn route_table(&self, i: usize, land: &Land) -> Option<Arc<RouteTable>> {
        match self {
            Self::Grown {
                of,
                inner_routes,
                outer_route,
                ..
            } => {
                if is_outer(i, *of) {
                    outer_route
                        .as_ref()
                        .filter(|rt| rt.matches_exact(land))
                        .map(Arc::clone)
                } else {
                    inner_routes
                        .get(i % 24)
                        .and_then(|r| r.as_ref())
                        .filter(|rt| rt.matches_exact(land))
                        .map(Arc::clone)
                }
            }
            Self::Given(_) => None,
        }
    }

    fn land(&self, i: usize) -> Land {
        match self {
            Self::Grown {
                seed,
                of,
                homes,
                inner,
                inner_pool,
                outer,
                ..
            } => land_cached(
                *seed,
                i,
                *of,
                *homes,
                inner,
                Some(inner_pool),
                outer.as_deref(),
            ),
            Self::Given(all) => all[i].clone(),
        }
    }

    fn recycle(&self, i: usize, land: Land) {
        if let Self::Grown {
            of,
            inner,
            inner_pool,
            ..
        } = self
            && !is_outer(i, *of)
        {
            let k = i % 24;
            if k < inner.len() && k < inner_pool.len() {
                let tpl = &inner[k];
                if land.nodes.len() == tpl.nodes.len()
                    && land.places.len() == tpl.places.len()
                    && land.roads.len() == tpl.roads.len()
                {
                    let mut bucket = inner_pool[k].lock().unwrap_or_else(|e| e.into_inner());
                    if bucket.len() < 32 {
                        bucket.push(land);
                    }
                }
            }
        }
    }
}

fn resolve_cores(cores: usize) -> usize {
    match cores {
        _ if cfg!(target_arch = "wasm32") => 1,
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    }
}

fn env_flag(name: &str) -> bool {
    if cfg!(target_arch = "wasm32") {
        return false;
    }
    std::env::var_os(name).is_some_and(|v| v == "1")
}

fn env_resident() -> bool {
    env_flag("FP_ERIS_RESIDENT")
}

struct PoolState {
    generation: u64,
    shutdown: bool,
    task: Option<Arc<dyn Fn() + Send + Sync>>,
    active_bg: usize,
    done_bg: usize,
    panicked: bool,
}

struct PoolShared {
    state: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

/// Persistent pure-`std` worker pool using `AtomicUsize` work-stealing across
/// quarters. The calling thread participates as worker 0, so a pool of width
/// `max_workers` spawns `max_workers - 1` background threads and joins all of
/// them cleanly on `Drop`.
struct WorkerPool {
    max_workers: usize,
    shared: Arc<PoolShared>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl std::fmt::Debug for WorkerPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkerPool")
            .field("max_workers", &self.max_workers)
            .field("bg_threads", &self.handles.len())
            .finish()
    }
}

impl WorkerPool {
    fn new(max_workers: usize) -> Self {
        let max_workers = max_workers.max(1);
        let n_bg = if cfg!(target_arch = "wasm32") {
            0
        } else {
            max_workers.saturating_sub(1)
        };
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                generation: 0,
                shutdown: false,
                task: None,
                active_bg: 0,
                done_bg: 0,
                panicked: false,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        // Construct `Self` before spawning so `Drop` cleanly shuts down any
        // already-spawned threads if a later spawn fails or unwinds.
        let mut pool = Self {
            max_workers: 1,
            shared,
            handles: Vec::with_capacity(n_bg),
        };
        for tid in 0..n_bg {
            let shared = Arc::clone(&pool.shared);
            let spawned = std::thread::Builder::new()
                .name(format!("eris-city-{tid}"))
                .spawn(move || {
                    let mut my_gen = 0u64;
                    loop {
                        let task = {
                            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                            while !st.shutdown && (st.generation == my_gen || tid >= st.active_bg) {
                                st = shared.work_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                            if st.shutdown {
                                break;
                            }
                            my_gen = st.generation;
                            st.task.clone()
                        };
                        if let Some(f) = task {
                            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                move || {
                                    f();
                                },
                            ));
                            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                            if res.is_err() {
                                st.panicked = true;
                            }
                            st.done_bg += 1;
                            if st.done_bg == st.active_bg {
                                shared.done_cv.notify_one();
                            }
                        }
                    }
                });
            match spawned {
                Ok(h) => pool.handles.push(h),
                Err(_) => break,
            }
        }
        pool.max_workers = pool.handles.len() + 1;
        pool
    }

    fn map<In, Out, F>(&mut self, items: Vec<In>, workers: usize, f: F) -> Vec<Out>
    where
        In: Send + 'static,
        Out: Send + 'static,
        F: Fn(In) -> Out + Send + Sync + 'static,
    {
        let len = items.len();
        if len == 0 {
            return Vec::new();
        }
        let effective = workers.min(len).min(self.max_workers);
        if effective < 2 || self.handles.is_empty() {
            return items.into_iter().map(f).collect();
        }
        let active_bg = (effective - 1).min(self.handles.len());
        let slots: Arc<Vec<Mutex<Option<In>>>> = Arc::new(
            items
                .into_iter()
                .map(|item| Mutex::new(Some(item)))
                .collect(),
        );
        let next_idx = Arc::new(AtomicUsize::new(0));
        let outputs: Arc<Mutex<Vec<Vec<(usize, Out)>>>> =
            Arc::new(Mutex::new(Vec::with_capacity(active_bg + 1)));
        let f = Arc::new(f);

        let slots_w = Arc::clone(&slots);
        let next_w = Arc::clone(&next_idx);
        let outputs_w = Arc::clone(&outputs);
        let f_w = Arc::clone(&f);
        let job: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            let mut local = Vec::new();
            loop {
                let idx = next_w.fetch_add(1, Ordering::Relaxed);
                if idx >= len {
                    break;
                }
                let item = slots_w[idx].lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some(item) = item {
                    local.push((idx, f_w(item)));
                }
            }
            if !local.is_empty() {
                outputs_w
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(local);
            }
        });

        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.generation = st.generation.wrapping_add(1);
            st.task = Some(Arc::clone(&job));
            st.active_bg = active_bg;
            st.done_bg = 0;
            st.panicked = false;
            self.shared.work_cv.notify_all();
        }

        let caller_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job()));
        let worker_panicked = {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.done_bg < active_bg {
                st = self.shared.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            st.task = None;
            st.active_bg = 0;
            st.panicked
        };
        if let Err(payload) = caller_res {
            std::panic::resume_unwind(payload);
        }
        if worker_panicked {
            panic!("city worker pool panicked while executing batch");
        }

        let mut ordered: Vec<Option<Out>> = (0..len).map(|_| None).collect();
        let chunks = std::mem::take(&mut *outputs.lock().unwrap_or_else(|e| e.into_inner()));
        for chunk in chunks {
            for (idx, out) in chunk {
                ordered[idx] = Some(out);
            }
        }
        ordered
            .into_iter()
            .map(|out| out.expect("worker produced output for every item"))
            .collect()
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            st.task = None;
            st.active_bg = 0;
            self.shared.work_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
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
    /// Opt-in flag enabling turbo/batched stepping on unfolded quarters.
    pub turbo: bool,
    /// Opt-in flag keeping quarters resident as lossless `Box<World>` in RAM
    /// instead of folding/unfolding via `ELZ1` daily (`FP_ERIS_RESIDENT=1`).
    /// Off by default so stock `City` output stays bit-exact with folded runs.
    resident: bool,
    env_phase_wheel: bool,
    rumor_ring: bool,
    routine_macros: bool,
    far_wildlife_lod: bool,
    two_tier: Option<TwoTierLedger>,
    pool: Option<WorkerPool>,
}

#[inline]
fn isqrt_usize(n: usize) -> usize {
    let mut x = (n as f64).sqrt() as usize;
    while (x + 1).saturating_mul(x + 1) <= n {
        x += 1;
    }
    while x.saturating_mul(x) > n {
        x -= 1;
    }
    x
}

/// Quarter `i` of a city lies on a spiral round the middle, so that any number of
/// them makes a round town. Exact O(1) closed form matching the unit-step spiral.
fn spiral(i: usize) -> (i32, i32) {
    if i == 0 {
        return (0, 0);
    }
    let k = (isqrt_usize(i) + 1) / 2;
    let ring_start = (2 * k - 1) * (2 * k - 1);
    let t = i - ring_start;
    let side = 2 * k;
    let ki = k as i32;
    if t < side {
        (ki, 1 - ki + t as i32)
    } else if t < 2 * side {
        let u = (t - (side - 1)) as i32;
        (ki - u, ki)
    } else if t < 3 * side {
        let u = (t - (2 * side - 1)) as i32;
        (-ki, ki - u)
    } else {
        let u = (t - (3 * side - 1)) as i32;
        (-ki + u, -ki)
    }
}

fn is_outer(i: usize, of: usize) -> bool {
    let (x, y) = spiral(i);
    of <= 9 || {
        let side = (of as f32).sqrt() / 2.0;
        x.abs().max(y.abs()) as f32 >= side - 1.0 && y <= 0
    }
}

fn quarter_worth(seed: u64, i: usize, of: usize, x: i32, y: i32) -> f32 {
    // Dear in the middle and cheaper towards the edge, but for a hill here and a
    // railway there.
    let far = (x as f32).hypot(y as f32) / ((of as f32).sqrt() * 0.5).max(1.0);
    let luck = Rng::new(seed ^ 0x3a1e ^ (i as u64) << 20).bell();
    (1.35 - 0.5 * far.min(1.4) + 1.2 * (luck - 0.5)).clamp(0.6, 1.9)
}

/// The land of one quarter: the same again for the same numbers. Those on the edge
/// of the city have a farm, woods and water behind them.
fn land(seed: u64, i: usize, of: usize, homes: usize) -> Land {
    let (x, y) = spiral(i);
    let outer = is_outer(i, of);
    let span = Land::span(homes);
    let at = Vec2::new(x as f32, y as f32) * span - span * 0.5;
    let mut land = Land::quarter(seed, i, homes, at, outer);
    land.towns[0].worth = quarter_worth(seed, i, of, x, y);
    land
}

/// Clones or recycles a pre-built inner template when available (`!outer`),
/// avoiding re-generating, sorting, and re-running Dijkstra every day. Outer
/// quarters keep their own jittered wild positions while reusing the shared
/// `outer` Dijkstra tables and warming `near_tbl` / `kind_ranges`.
fn land_cached(
    seed: u64,
    i: usize,
    of: usize,
    homes: usize,
    inner: &[Land],
    inner_pool: Option<&[Mutex<Vec<Land>>]>,
    outer: Option<&Land>,
) -> Land {
    if is_outer(i, of) {
        let mut l = land(seed, i, of, homes);
        match outer {
            Some(tpl) => l.warm_ways_from(tpl),
            None => l.warm_ways(),
        }
        return l;
    }
    let k = i % 24;
    if inner.len() <= k {
        let mut l = land(seed, i, of, homes);
        l.warm_ways();
        return l;
    }
    let (x, y) = spiral(i);
    let span = Land::span(homes);
    let at = Vec2::new(x as f32, y as f32) * span - span * 0.5;
    let tpl = &inner[k];
    if let Some(pool) = inner_pool.and_then(|p| p.get(k))
        && let Some(mut l) = pool.lock().unwrap_or_else(|e| e.into_inner()).pop()
    {
        for (dst, &src) in l.nodes.iter_mut().zip(&tpl.nodes) {
            *dst = src + at;
        }
        for (dst, src) in l.places.iter_mut().zip(&tpl.places) {
            dst.pos = src.pos + at;
            dst.grass = src.grass;
            dst.scraps = src.scraps;
            dst.small.clone_from(&src.small);
            dst.here.clear();
        }
        l.towns[0].name = quarter_name(i);
        l.towns[0].worth = quarter_worth(seed, i, of, x, y);
        return l;
    }
    let mut l = tpl.clone();
    for n in &mut l.nodes {
        *n += at;
    }
    for p in &mut l.places {
        p.pos += at;
    }
    l.towns[0].name = quarter_name(i);
    l.towns[0].worth = quarter_worth(seed, i, of, x, y);
    l
}

/// Runs `work` over all of them, reusing a persistent pool when provided.
fn run_parallel<In, Out, F>(
    pool: Option<&mut WorkerPool>,
    items: Vec<In>,
    cores: usize,
    work: F,
) -> Vec<Out>
where
    In: Send + 'static,
    Out: Send + 'static,
    F: Fn(In) -> Out + Send + Sync + 'static,
{
    let workers = resolve_cores(cores);
    if workers < 2 || items.len() < 2 {
        return items.into_iter().map(work).collect();
    }
    if let Some(pool) = pool {
        return pool.map(items, workers, work);
    }
    let mut tmp = WorkerPool::new(workers.min(items.len()));
    tmp.map(items, workers, work)
}

impl City {
    /// `quarters` quarters with `homes` homes each. One of 150 homes has some 250
    /// people.
    pub fn new(seed: u64, quarters: usize, homes: usize) -> Self {
        let span = Land::span(homes);
        let needed = if quarters <= 9 {
            0
        } else {
            quarters.min(24)
        };
        let inner: Vec<Land> = (0..needed)
            .map(|k| {
                let mut l = Land::quarter(seed, k, homes, Vec2::ZERO, false);
                l.warm_ways();
                l
            })
            .collect();
        let inner_routes: Vec<Option<Arc<RouteTable>>> = inner
            .iter()
            .map(|l| RouteTable::from_land(l).map(Arc::new))
            .collect();
        let inner_pool: Vec<Mutex<Vec<Land>>> = (0..needed).map(|_| Mutex::new(Vec::new())).collect();
        let outer = (quarters > 0).then(|| {
            let mut l = Land::quarter(seed, 0, homes, Vec2::ZERO, true);
            l.warm_ways();
            Arc::new(l)
        });
        let outer_route = outer
            .as_deref()
            .and_then(RouteTable::from_land)
            .map(Arc::new);
        let ground = Ground::Grown {
            seed,
            of: quarters,
            homes,
            inner: Arc::new(inner),
            inner_pool: Arc::new(inner_pool),
            inner_routes: Arc::new(inner_routes),
            outer,
            outer_route,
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

    /// Creates a live two-tier [`City`] holding `target_people` across compact
    /// Tier-1 [`CohortQuarterSummary`] quarters that lazily hydrate into Tier-0
    /// [`World`] instances when brought into [`City::watch`] range and demote
    /// losslessly back to Tier 1 with folded snapshots when departed.
    pub fn two_tier(seed: u64, target_people: usize, homes_per_quarter: usize) -> Self {
        let homes = homes_per_quarter.max(12);
        let span = Land::span(homes);
        let mut tpl0 = Land::quarter(seed, 0, homes, Vec2::ZERO, false);
        tpl0.warm_ways();
        // Sample the exact natural living count of `tpl0` (residents + college students)
        // so cold quarter hydrations match `World::found(0)` cleanly with minimal pruning.
        let ppq = {
            let mut sample = World::empty(tpl0.clone(), seed);
            sample.found(0);
            (world_living(&sample) as usize).max(1)
        };
        let total_quarters = if target_people == 0 {
            1
        } else {
            target_people.div_ceil(ppq).max(1)
        };
        let needed = if total_quarters <= 9 {
            0
        } else {
            total_quarters.min(24)
        };
        let inner: Vec<Land> = if needed == 0 {
            Vec::new()
        } else {
            let workers = resolve_cores(0).min(needed);
            let mut rest = run_parallel(None, (1..needed).collect(), workers, move |k| {
                let mut l = Land::quarter(seed, k, homes, Vec2::ZERO, false);
                l.warm_ways();
                l
            });
            let mut all = Vec::with_capacity(needed);
            all.push(tpl0);
            all.append(&mut rest);
            all
        };
        let inner_routes: Vec<Option<Arc<RouteTable>>> = inner
            .iter()
            .map(|l| RouteTable::from_land(l).map(Arc::new))
            .collect();
        let inner_pool: Vec<Mutex<Vec<Land>>> =
            (0..needed).map(|_| Mutex::new(Vec::new())).collect();
        let outer = Some({
            let mut l = Land::quarter(seed, 0, homes, Vec2::ZERO, true);
            l.warm_ways();
            Arc::new(l)
        });
        let outer_route = outer
            .as_deref()
            .and_then(RouteTable::from_land)
            .map(Arc::new);
        let ground = Ground::Grown {
            seed,
            of: total_quarters,
            homes,
            inner: Arc::new(inner),
            inner_pool: Arc::new(inner_pool),
            inner_routes: Arc::new(inner_routes),
            outer,
            outer_route,
        };

        let rules = crate::living::world::Rules {
            keeps: Some(5),
            ..Default::default()
        };
        let base = (target_people as u64) / (total_quarters as u64);
        let extra = (target_people as u64) % (total_quarters as u64);
        let size = span.max_element() * 0.5;

        let mut quarters = Vec::with_capacity(total_quarters);
        let mut initial_pop = 0u64;
        let mut expected_money_cents = 0i64;
        for i in 0..total_quarters {
            let pop = base + u64::from((i as u64) < extra);
            let (x, y) = spiral(i);
            let centre = Vec2::new(x as f32 * span.x, y as f32 * span.y);
            let worth = quarter_worth(seed, i, total_quarters, x, y);
            let summary = make_bg_summary(seed, i, pop);
            let report = cohort_report(&summary, worth, homes, 0);
            initial_pop = initial_pop.saturating_add(summary.living);
            expected_money_cents = expected_money_cents.saturating_add(summary.total_money_cents);
            quarters.push(Quarter {
                name: quarter_name(i),
                centre,
                size,
                report,
                now: 0,
                state: State::Cohort(summary),
                arrives: Vec::new(),
                dirty_land: false,
            });
        }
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
            turbo: true,
            resident: false,
            env_phase_wheel: env_flag("FP_ERIS_TURBO"),
            rumor_ring: env_flag("FP_ERIS_RUMOR"),
            routine_macros: env_flag("FP_ERIS_MACRO"),
            far_wildlife_lod: env_flag("FP_ERIS_FAR_WILDLIFE"),
            two_tier: Some(TwoTierLedger {
                snapshots: BTreeMap::new(),
                delta_log: Vec::new(),
                delta_prev: Vec::new(),
                migrations: Vec::new(),
                live_meta: BTreeMap::new(),
                live_event_cursor: BTreeMap::new(),
                partial_day_skip: BTreeMap::new(),
                initial_pop,
                expected_pop: initial_pop,
                expected_money_cents,
                total_births: 0,
                total_newcomers: 0,
                total_deaths: 0,
                cohort_day: 0,
            }),
            pool: None,
        }
    }

    /// Creates a two-tier city backed by [`crate::living::lod::TwoTierCity`].
    pub fn new_two_tier(
        seed: u64,
        target_people: u64,
        people_per_quarter: usize,
        live_quarters: usize,
    ) -> crate::living::lod::TwoTierCity {
        crate::living::lod::TwoTierCity::with_population(
            seed,
            target_people,
            people_per_quarter,
            live_quarters,
        )
    }

    /// Creates and advances a stock [`crate::living::lod::TwoTierCity`] for `days`
    /// full days across both tiers, returning `(city, ms_per_day)`.
    pub fn run_two_tier_days(
        seed: u64,
        target_people: u64,
        people_per_quarter: usize,
        live_quarters: usize,
        days: u32,
        threads: usize,
    ) -> (crate::living::lod::TwoTierCity, f64) {
        let mut city = Self::new_two_tier(seed, target_people, people_per_quarter, live_quarters);
        let t0 = Instant::now();
        for _ in 0..days {
            city.step_day_background(threads);
            city.step_day_foreground(threads);
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ms_per_day = if days > 0 {
            elapsed_ms / f64::from(days)
        } else {
            0.0
        };
        (city, ms_per_day)
    }

    /// Enables turbo stepping on open quarters and every quarter unfolded
    /// during [`City::advance`] or [`City::watch`].
    pub fn enable_turbo(&mut self) {
        self.turbo = true;
        for q in &mut self.quarters {
            if let State::Open(w) | State::Resident(w) = &mut q.state {
                w.enable_turbo();
            }
        }
    }

    /// Enables O(1) venue rumor ring replacement (`FP_ERIS_RUMOR=1`).
    pub fn enable_rumor_ring(&mut self) {
        self.rumor_ring = true;
        for q in &mut self.quarters {
            if let State::Open(w) | State::Resident(w) = &mut q.state {
                w.enable_rumor_ring();
            }
        }
    }

    /// Enables routine-compiled macro scheduling (`FP_ERIS_MACRO=1`).
    pub fn enable_routine_macros(&mut self) {
        self.routine_macros = true;
        for q in &mut self.quarters {
            if let State::Open(w) | State::Resident(w) = &mut q.state {
                w.enable_routine_macros();
            }
        }
    }

    /// Enables 3-hour macro-cadence stepping for unwatched far-quarter animals
    /// (`FP_ERIS_FAR_WILDLIFE=1`).
    pub fn enable_far_wildlife_lod(&mut self) {
        self.far_wildlife_lod = true;
        for q in &mut self.quarters {
            if let State::Open(w) | State::Resident(w) = &mut q.state {
                w.enable_far_wildlife_lod();
            }
        }
    }

    /// Whether this city uses the integrated two-tier Tier-0 + Tier-1 cohort engine.
    pub fn is_two_tier(&self) -> bool {
        self.two_tier.is_some()
    }

    /// Number of currently open Tier-0 quarters.
    pub fn open_quarters(&self) -> usize {
        self.quarters
            .iter()
            .filter(|q| matches!(q.state, State::Open(_)))
            .count()
    }

    /// Number of currently folded Tier-1 cohort quarters.
    pub fn cohort_quarters(&self) -> usize {
        self.quarters
            .iter()
            .filter(|q| matches!(q.state, State::Cohort(_)))
            .count()
    }

    /// Returns whether lossless resident `Box<World>` caching is enabled.
    pub fn is_resident(&self) -> bool {
        self.resident
    }

    /// Toggles lossless resident `Box<World>` caching for inactive quarters.
    /// Turning this off folds any currently resident inactive quarters back to `ELZ1`.
    pub fn set_resident(&mut self, on: bool) {
        self.resident = on;
        if !on {
            let _ = self.evict_resident();
        }
    }

    /// Folds all `State::Resident` quarters into compressed `State::Folded` frames
    /// in parallel, returning total folded bytes across the city.
    pub fn evict_resident(&mut self) -> usize {
        let mut to_fold: Vec<(usize, bool, Box<World>)> = Vec::new();
        for (i, q) in self.quarters.iter_mut().enumerate() {
            if matches!(q.state, State::Resident(_)) {
                let State::Resident(w) =
                    std::mem::replace(&mut q.state, State::Folded(Box::default()))
                else {
                    unreachable!("checked Resident above");
                };
                let dirty_land = q.dirty_land;
                q.dirty_land = false;
                to_fold.push((i, dirty_land, w));
            }
        }
        if !to_fold.is_empty() {
            let ground = self.ground.clone();
            let wanted = resolve_cores(self.cores).min(to_fold.len());
            if wanted >= 2
                && self
                    .pool
                    .as_ref()
                    .is_none_or(|p| p.max_workers < wanted)
            {
                self.pool = Some(WorkerPool::new(wanted));
            }
            let folded: Vec<(usize, Box<[u8]>)> = run_parallel(
                self.pool.as_mut(),
                to_fold,
                self.cores,
                move |(i, dirty_land, w)| {
                    let (bytes, land, _) =
                        with_fold_scratch(|sc| w.fold_profiled_with(false, sc));
                    if !dirty_land {
                        ground.recycle(i, land);
                    }
                    (i, bytes)
                },
            );
            for (i, bytes) in folded {
                self.quarters[i].state = State::Folded(bytes);
            }
        }
        self.bytes()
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
        let resident = env_resident();
        let workers = resolve_cores(0).min(quarters.max(1));
        let meta: Vec<(usize, String, Vec2, f32)> = (0..quarters)
            .map(|i| {
                let (name, centre, size) = about(i);
                (i, name, centre, size)
            })
            .collect();
        let g_work = ground.clone();
        // Use a one-shot parallel batch for founding and initialize `self.pool`
        // lazily on the first parallel `live`/`evict_resident` call so `cores == 1`
        // or idle `City` instances hold zero persistent background threads.
        let quarters: Vec<Quarter> =
            run_parallel(None, meta, workers, move |(i, name, centre, size)| {
                let land = g_work.land(i);
                let rt = g_work.route_table(i, &land);
                let mut w = World::empty(land, seed ^ (i as u64) << 32);
                w.route_table = rt;
                w.rules = rules;
                w.found(0);
                let report = w.quarter_report();
                let state = if resident {
                    State::Resident(Box::new(w))
                } else {
                    let (folded, land, _) =
                        with_fold_scratch(|sc| w.fold_profiled_with(false, sc));
                    g_work.recycle(i, land);
                    State::Folded(folded)
                };
                Quarter {
                    name,
                    centre,
                    size,
                    report,
                    now: 0,
                    state,
                    arrives: Vec::new(),
                    dirty_land: false,
                }
            });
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
            turbo: false,
            resident,
            env_phase_wheel: env_flag("FP_ERIS_TURBO"),
            rumor_ring: env_flag("FP_ERIS_RUMOR"),
            routine_macros: env_flag("FP_ERIS_MACRO"),
            far_wildlife_lod: env_flag("FP_ERIS_FAR_WILDLIFE"),
            two_tier: None,
            pool: None,
        }
    }

    pub fn people(&self) -> usize {
        if self.two_tier.is_some() {
            let mut total = 0u64;
            for q in &self.quarters {
                let q_pop = match &q.state {
                    State::Open(w) | State::Resident(w) => world_living(w),
                    State::Cohort(s) => s.living,
                    State::Folded(_) => u64::from(q.report.people),
                };
                total = total.saturating_add(q_pop);
                for h in &q.arrives {
                    total = total.saturating_add(h.movers.len() as u64);
                }
            }
            return total as usize;
        }
        self.quarters.iter().map(|q| q.report.people as usize).sum()
    }

    /// Bytes that the folded or cohort quarters take.
    pub fn bytes(&self) -> usize {
        let base: usize = self
            .quarters
            .iter()
            .map(|q| match &q.state {
                State::Folded(b) => b.len(),
                State::Cohort(_) => core::mem::size_of::<CohortQuarterSummary>(),
                State::Open(_) | State::Resident(_) => 0,
            })
            .sum();
        if let Some(tt) = &self.two_tier {
            base.saturating_add(
                tt.snapshots
                    .values()
                    .map(|s| s.bytes.len())
                    .sum::<usize>(),
            )
            .saturating_add(
                tt.delta_log
                    .len()
                    .saturating_mul(core::mem::size_of::<CausalDelta>()),
            )
            .saturating_add(
                tt.delta_prev
                    .len()
                    .saturating_mul(core::mem::size_of::<u32>()),
            )
            .saturating_add(
                tt.migrations
                    .len()
                    .saturating_mul(core::mem::size_of::<MigrationRecord>()),
            )
        } else {
            base
        }
    }

    /// Variable per-quarter Tier-1 RAM footprint across all Cohort quarters
    /// (including `Quarter` metadata, `name` heap capacity, `view` reports,
    /// folded snapshots, delta log, and migration ledger).
    ///
    /// Constant shared [`Ground::Grown`] land/route templates (~2–3 MiB amortized
    /// across all quarters independent of city size) are excluded so this reports
    /// the scaling per-citizen Tier-1 memory footprint.
    pub fn tier1_bytes(&self) -> usize {
        let mut total = 0usize;
        for q in &self.quarters {
            if matches!(q.state, State::Cohort(_)) {
                total = total
                    .saturating_add(core::mem::size_of::<Quarter>())
                    .saturating_add(q.name.capacity())
                    .saturating_add(core::mem::size_of::<Report>());
            }
        }
        if let Some(tt) = &self.two_tier {
            total = total
                .saturating_add(
                    tt.snapshots
                        .values()
                        .map(|s| {
                            s.bytes.len()
                                + core::mem::size_of::<(usize, QuarterSnapshot)>()
                        })
                        .sum::<usize>(),
                )
                .saturating_add(
                    tt.delta_log
                        .len()
                        .saturating_mul(core::mem::size_of::<CausalDelta>()),
                )
                .saturating_add(
                    tt.delta_prev
                        .len()
                        .saturating_mul(core::mem::size_of::<u32>()),
                )
                .saturating_add(
                    tt.migrations
                        .len()
                        .saturating_mul(core::mem::size_of::<MigrationRecord>()),
                );
        }
        total
    }

    /// Exact integer conservation audit across Tier 0 + Tier 1.
    pub fn conservation_invariants(&self) -> ConservationCheck {
        let mut total_living = 0u64;
        let mut total_money_i128 = 0i128;
        for (i, q) in self.quarters.iter().enumerate() {
            match &q.state {
                State::Open(w) | State::Resident(w) => {
                    total_living = total_living.saturating_add(world_living(w));
                    total_money_i128 += i128::from(w.all_money());
                }
                State::Cohort(s) => {
                    total_living = total_living.saturating_add(s.living);
                    total_money_i128 += i128::from(s.total_money_cents);
                }
                State::Folded(_) => {
                    let w = self.read(i);
                    total_living = total_living.saturating_add(world_living(&w));
                    total_money_i128 += i128::from(w.all_money());
                }
            }
            for h in &q.arrives {
                total_living = total_living.saturating_add(h.movers.len() as u64);
            }
        }
        let total_money_cents =
            total_money_i128.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        if let Some(tt) = &self.two_tier {
            let pop_err = (i128::from(total_living) - i128::from(tt.expected_pop))
                .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
            let money_err_cents = (total_money_i128 - i128::from(tt.expected_money_cents))
                .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
            let ledger_expected = i128::from(tt.initial_pop)
                + i128::from(tt.total_births)
                + i128::from(tt.total_newcomers)
                - i128::from(tt.total_deaths);
            let ledger_balanced = ledger_expected == i128::from(total_living);
            ConservationCheck {
                total_living,
                expected_living: tt.expected_pop,
                pop_err,
                total_money_cents,
                expected_money_cents: tt.expected_money_cents,
                money_err_cents,
                total_births: tt.total_births,
                total_newcomers: tt.total_newcomers,
                total_deaths: tt.total_deaths,
                ledger_balanced,
            }
        } else {
            ConservationCheck {
                total_living,
                expected_living: total_living,
                pop_err: 0,
                total_money_cents,
                expected_money_cents: total_money_cents,
                money_err_cents: 0,
                total_births: 0,
                total_newcomers: 0,
                total_deaths: 0,
                ledger_balanced: true,
            }
        }
    }

    /// Reconciles the two-tier accounting ledger after direct caller mutations to
    /// an open quarter via [`City::open`].
    pub fn reconcile_open(&mut self) {
        let Some(tt) = self.two_tier.as_mut() else {
            return;
        };
        let mut money_delta: i128 = 0;
        for (i, q) in self.quarters.iter_mut().enumerate() {
            let State::Open(w) = &q.state else { continue };
            let prev = tt.live_meta.get(&i).copied();
            let prev_cursor = tt.live_event_cursor.get(&i).copied().unwrap_or(0);
            let newcomers = count_newcomers_since(w, prev_cursor);
            let cur_cursor = world_last_event_id(w);
            let seed = prev.map_or_else(
                || mix64(self.seed ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                |p| p.seed,
            );
            let mut next = summarize_world(w, prev.as_ref(), seed);
            if let Some(p) = prev {
                let diff = i128::from(next.living) - i128::from(p.living);
                tt.record_pop_diff(&mut next, diff, newcomers);
                money_delta += i128::from(next.total_money_cents) - i128::from(p.total_money_cents);
            }
            tt.live_meta.insert(i, next);
            tt.live_event_cursor.insert(i, cur_cursor);
            q.now = w.now;
            q.report = w.quarter_report();
        }
        if money_delta != 0 {
            tt.expected_money_cents = (i128::from(tt.expected_money_cents) + money_delta)
                .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        }
        self.view = Arc::new(self.quarters.iter().map(|q| q.report).collect());
    }

    /// Deterministic state hash across all quarters (Tier 0 + Tier 1) and deltas.
    pub fn state_hash(&self) -> u64 {
        let mut h = mix64(
            self.seed
                ^ u64::from(self.now).wrapping_mul(0x517c_c1b7_2722_0a95)
                ^ self.moves.wrapping_mul(0x94d0_49bb_1331_11eb),
        );
        for (i, q) in self.quarters.iter().enumerate() {
            h = mix64(h ^ (i as u64) ^ (u64::from(q.now) << 32));
            match &q.state {
                State::Cohort(s) => {
                    h = mix64(h ^ 0xC040 ^ s.living);
                    h = mix64(h ^ s.total_money_cents as u64);
                    h = mix64(h ^ s.employed);
                    h = mix64(h ^ s.births_total ^ (s.deaths_total << 16));
                    h = mix64(h ^ s.crimes_total ^ (s.marriages_total << 16));
                    h = mix64(h ^ s.food_units as u64);
                    h = mix64(
                        h ^ (u64::from(s.wealth_gini_x1000) << 32)
                            ^ (u64::from(s.rough_x1000) << 16)
                            ^ u64::from(s.mood_x1000 as u16),
                    );
                    h = mix64(h ^ u64::from(s.day_stamp) ^ (u64::from(s.delta_log_head) << 32));
                    for &b in &s.age_buckets {
                        h = mix64(h ^ u64::from(b));
                    }
                    h = mix64(
                        h ^ (q.arrives.len() as u64)
                            ^ (queued_arrives_pop(&q.arrives) << 32),
                    );
                }
                State::Open(w) | State::Resident(w) => {
                    h = mix64(h ^ 0x09E4 ^ world_living(w));
                    h = mix64(h ^ w.all_money() as u64);
                    h = mix64(h ^ w.tally.decisions ^ (w.tally.trips << 24));
                    h = mix64(h ^ (w.book.events.len() as u64) ^ (u64::from(w.now) << 32));
                }
                State::Folded(b) => {
                    h = mix64(h ^ 0xF01D ^ b.len() as u64);
                }
            }
        }
        if let Some(tt) = &self.two_tier {
            h = mix64(
                h ^ tt.delta_log.len() as u64
                    ^ (u64::from(tt.cohort_day) << 32)
                    ^ tt.total_newcomers.wrapping_mul(0x9e37_79b9_7f4a_7c15),
            );
            for (&qi, &skip_day) in &tt.partial_day_skip {
                h = mix64(h ^ (qi as u64) ^ (u64::from(skip_day) << 32));
            }
            for d in &tt.delta_log {
                h = mix64(h ^ d.money_delta() as u64);
                h = mix64(
                    h ^ u64::from(d.pop_delta() as u32)
                        ^ (u64::from(d.day()) << 32)
                        ^ (u64::from(d.kind() as u8) << 60),
                );
            }
        }
        h
    }

    /// Everything within `radius` of `centre` lives with the clock from now on, and
    /// can be reached with [`City::open`]. The rest is folded up (or demoted back
    /// to Tier-1 cohorts with lossless snapshots in two-tier mode).
    pub fn watch(&mut self, near: Option<(Vec2, f32)>) {
        self.near = near;
        if self.two_tier.is_some() {
            self.watch_two_tier(near);
            return;
        }
        let now = self.now;
        let mut batch: Vec<usize> = Vec::new();
        for (i, q) in self.quarters.iter().enumerate() {
            if self.is_near(q) != matches!(q.state, State::Open(_)) {
                batch.push(i);
            }
        }
        self.live(&batch, |_| now, false);
        for q in &mut self.quarters {
            if let State::Open(w) = &mut q.state {
                w.watch(near);
            }
        }
    }

    fn watch_two_tier(&mut self, near: Option<(Vec2, f32)>) {
        let city_now = self.now;
        let rules = self.rules;
        let turbo = self.turbo;
        let env_phase_wheel = self.env_phase_wheel;
        let rumor_ring = self.rumor_ring;
        let routine_macros = self.routine_macros;
        let far_wildlife_lod = self.far_wildlife_lod;

        // 1. Demote departing Open -> Cohort losslessly (calling `w.watch(None)` first).
        let mut departing: Vec<(usize, bool, CohortQuarterSummary, Box<World>)> = Vec::new();
        let mut all_leaving: Vec<Household> = Vec::new();
        for i in 0..self.quarters.len() {
            let is_open = matches!(self.quarters[i].state, State::Open(_));
            if is_open && !self.is_near(&self.quarters[i]) {
                let q = &mut self.quarters[i];
                let State::Open(mut w) =
                    std::mem::replace(&mut q.state, State::Cohort(CohortQuarterSummary::default()))
                else {
                    unreachable!("checked Open above");
                };
                w.watch(None);
                let mut arrives = std::mem::take(&mut q.arrives);
                let arrived_pop = queued_arrives_pop(&arrives);
                for h in arrives.drain(..) {
                    w.comes_in(h);
                }
                let mut leaving = std::mem::take(&mut w.leaving);
                let moved_out_pop = queued_arrives_pop(&leaving);
                let q_now = w.now;
                let rep = w.quarter_report();
                let dirty_land = q.dirty_land;
                q.dirty_land = false;
                q.now = q_now;
                q.report = rep;
                let tt = self.two_tier.as_mut().expect("checked two_tier");
                let prev = tt.live_meta.remove(&i);
                let prev_cursor = tt.live_event_cursor.remove(&i).unwrap_or(0);
                let newcomers = count_newcomers_since(&w, prev_cursor);
                let seed = prev.map_or_else(
                    || mix64(self.seed ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                    |p| p.seed,
                );
                let mut next = summarize_world(&w, prev.as_ref(), seed);
                if let Some(p) = prev {
                    let diff = i128::from(next.living.saturating_add(moved_out_pop))
                        - i128::from(p.living.saturating_add(arrived_pop));
                    tt.record_pop_diff(&mut next, diff, newcomers);
                }
                if !q_now.is_multiple_of(DAY) {
                    tt.partial_day_skip.insert(i, q_now / DAY + 1);
                } else {
                    tt.partial_day_skip.remove(&i);
                }
                all_leaving.append(&mut leaving);
                departing.push((i, dirty_land, next, w));
            }
        }
        if !departing.is_empty() {
            let ground = self.ground.clone();
            let wanted = resolve_cores(self.cores).min(departing.len());
            if wanted >= 2
                && self
                    .pool
                    .as_ref()
                    .is_none_or(|p| p.max_workers < wanted)
            {
                self.pool = Some(WorkerPool::new(wanted));
            }
            let folded: Vec<(usize, CohortQuarterSummary, Box<[u8]>)> = run_parallel(
                self.pool.as_mut(),
                departing,
                self.cores,
                move |(i, dirty_land, summary, w)| {
                    let (bytes, land, _) =
                        with_fold_scratch(|sc| w.fold_profiled_with(false, sc));
                    if !dirty_land {
                        ground.recycle(i, land);
                    }
                    (i, summary, bytes)
                },
            );
            let tt = self.two_tier.as_mut().expect("checked two_tier");
            for (i, summary, bytes) in folded {
                let delta_head = summary.delta_log_head;
                tt.snapshots
                    .insert(i, QuarterSnapshot { bytes, delta_head });
                self.quarters[i].state = State::Cohort(summary);
            }
        }

        // 2. Hydrate entering Cohort -> Open (restoring snapshot & rebasing cursors if revisited).
        struct HydrateJob {
            q_idx: usize,
            summary: CohortQuarterSummary,
            snap: Option<QuarterSnapshot>,
            deltas: Vec<CausalDelta>,
            arrives: Vec<Household>,
        }
        let mut entering: Vec<HydrateJob> = Vec::new();
        for i in 0..self.quarters.len() {
            if matches!(self.quarters[i].state, State::Cohort(_))
                && self.is_near(&self.quarters[i])
            {
                let State::Cohort(summary) = self.quarters[i].state else {
                    unreachable!("checked Cohort above");
                };
                let tt = self.two_tier.as_mut().expect("checked two_tier");
                tt.partial_day_skip.remove(&i);
                let snap = tt.snapshots.remove(&i);
                let since = snap.as_ref().map_or(NO_DELTA, |sn| sn.delta_head);
                let deltas = tt.deltas_since(summary.delta_log_head, since);
                let arrives = std::mem::take(&mut self.quarters[i].arrives);
                entering.push(HydrateJob {
                    q_idx: i,
                    summary,
                    snap,
                    deltas,
                    arrives,
                });
            }
        }
        if !entering.is_empty() {
            let ground = self.ground.clone();
            let wanted = resolve_cores(self.cores).min(entering.len());
            if wanted >= 2
                && self
                    .pool
                    .as_ref()
                    .is_none_or(|p| p.max_workers < wanted)
            {
                self.pool = Some(WorkerPool::new(wanted));
            }
            let hydrated: Vec<(
                usize,
                CohortQuarterSummary,
                u64,
                u64,
                u64,
                EventId,
                Report,
                Box<World>,
                Vec<Household>,
            )> = run_parallel(
                self.pool.as_mut(),
                entering,
                self.cores,
                move |mut job| {
                    let land = ground.land(job.q_idx);
                    let rt = ground.route_table(job.q_idx, &land);
                    let mut w = hydrate_cohort_world(
                        land,
                        rules,
                        &job.summary,
                        job.snap.as_ref(),
                        &job.deltas,
                        city_now,
                    );
                    w.route_table = rt;
                    let arrived_pop = queued_arrives_pop(&job.arrives);
                    for h in job.arrives.drain(..) {
                        w.comes_in(h);
                    }
                    apply_world_accelerators(
                        &mut w,
                        turbo,
                        env_phase_wheel,
                        rumor_ring,
                        routine_macros,
                        far_wildlife_lod,
                    );
                    let pre_cursor = world_last_event_id(&w);
                    if city_now > w.now {
                        w.advance(city_now - w.now);
                    }
                    let leaving = std::mem::take(&mut w.leaving);
                    let moved_out_pop = queued_arrives_pop(&leaving);
                    let newcomers = count_newcomers_since(&w, pre_cursor);
                    let cur_cursor = world_last_event_id(&w);
                    let rep = w.quarter_report();
                    (
                        job.q_idx,
                        job.summary,
                        arrived_pop,
                        moved_out_pop,
                        newcomers,
                        cur_cursor,
                        rep,
                        Box::new(w),
                        leaving,
                    )
                },
            );
            let tt = self.two_tier.as_mut().expect("checked two_tier");
            for (i, prev, arrived_pop, moved_out_pop, newcomers, cur_cursor, rep, w, mut leaving) in
                hydrated
            {
                let mut next = summarize_world(&w, Some(&prev), prev.seed);
                let diff = i128::from(next.living.saturating_add(moved_out_pop))
                    - i128::from(prev.living.saturating_add(arrived_pop));
                tt.record_pop_diff(&mut next, diff, newcomers);
                tt.live_meta.insert(i, next);
                tt.live_event_cursor.insert(i, cur_cursor);
                let q = &mut self.quarters[i];
                q.now = w.now;
                q.report = rep;
                q.dirty_land = false;
                q.state = State::Open(w);
                all_leaving.append(&mut leaving);
            }
        }

        // Route emigrants drained during demotion and hydration catch-up without loss.
        self.route_leaving(all_leaving);

        // 3. Apply watch region to every currently Open quarter.
        for q in &mut self.quarters {
            if let State::Open(w) = &mut q.state {
                w.watch(near);
            }
        }
        self.view = Arc::new(self.quarters.iter().map(|q| q.report).collect());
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
        let q = &mut self.quarters[quarter];
        match &mut q.state {
            State::Open(w) => {
                q.dirty_land = true;
                Some(w)
            }
            State::Resident(_) | State::Folded(_) | State::Cohort(_) => None,
        }
    }

    /// A copy of any quarter as it was when it last lived, to read in.
    pub fn read(&self, quarter: usize) -> World {
        match &self.quarters[quarter].state {
            State::Open(w) | State::Resident(w) => World::clone(w),
            State::Folded(b) => World::unfold(self.ground.land(quarter), b),
            State::Cohort(s) => {
                let land = self.ground.land(quarter);
                let (snap, deltas) = match &self.two_tier {
                    Some(tt) => {
                        let snap = tt.snapshots.get(&quarter);
                        let since = snap.map_or(NO_DELTA, |sn| sn.delta_head);
                        (snap, tt.deltas_since(s.delta_log_head, since))
                    }
                    None => (None, Vec::new()),
                };
                let target_now = self.now.max(self.quarters[quarter].now);
                let mut w = hydrate_cohort_world(land, self.rules, s, snap, &deltas, target_now);
                for h in self.quarters[quarter].arrives.iter().cloned() {
                    w.comes_in(h);
                }
                w
            }
        }
    }

    /// Lives on for some seconds. Far quarters take turns: each lives a whole day at
    /// a time, once a day. In two-tier mode, Cohort quarters step in parallel on day
    /// boundaries while near Open quarters step in parallel via Tier 0.
    pub fn advance(&mut self, seconds: Time) {
        if self.two_tier.is_some() {
            self.advance_two_tier(seconds);
            return;
        }
        let profile = profile_enabled();
        let mut total = CityProfile::default();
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
            let p = self.live(&batch, |i| if near(i) { step } else { night }, profile);
            if profile {
                total.add(p);
            }
        }
        if profile && total.quarters > 0 {
            let ms = |ns: u64| ns as f64 / 1_000_000.0;
            let q = total.quarters.max(1);
            let a = total.adv;
            eprintln!(
                "[city.profile] q={} land={:.1}ms inflate={:.1}ms u_post={:.1}ms unpack={:.1}ms adv={:.1}ms rep={:.1}ms pack={:.1}ms f_post={:.1}ms deflate={:.1}ms plain={}B/q folded={}B/q",
                total.quarters,
                ms(total.land_ns),
                ms(total.inflate_ns),
                ms(total.unfold_post_ns),
                ms(total.unpack_ns),
                ms(total.advance_ns),
                ms(total.report_ns),
                ms(total.pack_ns),
                ms(total.fold_post_ns),
                ms(total.deflate_ns),
                total.plain_bytes / q,
                total.folded_bytes / q,
            );
            eprintln!(
                "[city.adv] wakes={} stale={} dec={} an_dec={} hourly={:.1}ms (settle={:.1} love={:.1} inner={:.1} ways={:.1} stuff={:.1} danger={:.1}) feel={:.1}ms weigh={:.1}ms decide={:.1}ms set_off={:.1}ms arrive={:.1}ms",
                a.wakes,
                a.stale_alarms,
                a.decisions,
                a.animal_dec,
                ms(a.hourly_ns),
                ms(a.settle_ns),
                ms(a.love_ns),
                ms(a.inner_ns),
                ms(a.ways_ns),
                ms(a.stuff_ns),
                ms(a.danger_ns),
                ms(a.feel_ns),
                ms(a.weigh_ns),
                ms(a.decide_ns),
                ms(a.set_off_ns),
                ms(a.arrive_ns),
            );
            eprintln!(
                "[city.adv2] walked={:.1}ms passes={:.1}ms steps={:.1}ms begin={:.1}ms finish_p={:.1}ms learn={:.1}ms animal={:.1}ms",
                ms(a.walked_ns),
                ms(a.passes_ns),
                ms(a.steps_ns),
                ms(a.begin_ns),
                ms(a.finish_p_ns),
                ms(a.learn_ns),
                ms(a.animal_ns),
            );
            eprintln!(
                "[city.meet] calls={} meets={} evicts={} told={} learned={} collect={:.1}ms ties={:.1}ms gossip={:.1}ms social={:.1}ms court={:.1}ms help={:.1}ms",
                a.meet_calls,
                a.meets,
                a.tie_evicts,
                a.gossip_told,
                a.gossip_learned,
                ms(a.meet_collect_ns),
                ms(a.meet_ties_ns),
                ms(a.meet_gossip_ns),
                ms(a.meet_social_ns),
                ms(a.meet_court_ns),
                ms(a.meet_help_ns),
            );
        }
    }

    fn advance_two_tier(&mut self, seconds: Time) {
        if seconds == 0 {
            return;
        }
        let end = self.now + seconds;
        while self.now < end {
            let next_day_time = (self.now / DAY + 1).saturating_mul(DAY);
            let step = end.min(next_day_time);
            let dt = step - self.now;
            self.now = step;

            self.step_open_two_tier(dt);

            let target_day = self.now / DAY;
            let mut stepped_cohorts = false;
            while self
                .two_tier
                .as_ref()
                .is_some_and(|tt| tt.cohort_day < target_day)
            {
                let next_d = self.two_tier.as_ref().expect("checked two_tier").cohort_day + 1;
                if let Err(payload) = self.step_cohorts_day(next_d) {
                    std::panic::resume_unwind(payload);
                }
                stepped_cohorts = true;
            }

            if stepped_cohorts || self.now.is_multiple_of(HOUR) {
                self.view = Arc::new(self.quarters.iter().map(|q| q.report).collect());
            }
        }
    }

    fn step_open_two_tier(&mut self, dt: Time) {
        if dt == 0 {
            return;
        }
        let mut open_jobs: Vec<(usize, Box<World>, Vec<Household>)> = Vec::new();
        for (i, q) in self.quarters.iter_mut().enumerate() {
            if matches!(q.state, State::Open(_)) {
                let State::Open(w) =
                    std::mem::replace(&mut q.state, State::Cohort(CohortQuarterSummary::default()))
                else {
                    unreachable!("checked Open above");
                };
                let arrives = std::mem::take(&mut q.arrives);
                open_jobs.push((i, w, arrives));
            }
        }
        if open_jobs.is_empty() {
            return;
        }
        let view = Arc::clone(&self.view);
        let rules = self.rules;
        let turbo = self.turbo;
        let env_phase_wheel = self.env_phase_wheel;
        let rumor_ring = self.rumor_ring;
        let routine_macros = self.routine_macros;
        let far_wildlife_lod = self.far_wildlife_lod;

        let wanted = resolve_cores(self.cores).min(open_jobs.len());
        if wanted >= 2
            && self
                .pool
                .as_ref()
                .is_none_or(|p| p.max_workers < wanted)
        {
            self.pool = Some(WorkerPool::new(wanted));
        }
        let done: Vec<(usize, Box<World>, Report, u64, Vec<Household>)> = run_parallel(
            self.pool.as_mut(),
            open_jobs,
            self.cores,
            move |(i, mut w, mut arrives)| {
                apply_world_accelerators(
                    &mut w,
                    turbo,
                    env_phase_wheel,
                    rumor_ring,
                    routine_macros,
                    far_wildlife_lod,
                );
                w.rules = rules;
                w.city = Some(View {
                    here: i as u32,
                    all: Arc::clone(&view),
                });
                let arrived_pop: u64 = arrives.iter().map(|h| h.movers.len() as u64).sum();
                for h in arrives.drain(..) {
                    w.comes_in(h);
                }
                w.advance(dt);
                let leaving = std::mem::take(&mut w.leaving);
                let rep = w.quarter_report();
                (i, w, rep, arrived_pop, leaving)
            },
        );

        let mut all_leaving: Vec<Household> = Vec::new();
        {
            let tt = self.two_tier.as_mut().expect("checked two_tier");
            for (i, w, rep, arrived_pop, mut leaving) in done {
                let moved_out_pop: u64 = leaving.iter().map(|h| h.movers.len() as u64).sum();
                let prev = tt.live_meta.get(&i).copied();
                let prev_cursor = tt.live_event_cursor.get(&i).copied().unwrap_or(0);
                let newcomers = count_newcomers_since(&w, prev_cursor);
                let cur_cursor = world_last_event_id(&w);
                let seed = prev.map_or_else(
                    || mix64(self.seed ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                    |p| p.seed,
                );
                let mut next = summarize_world(&w, prev.as_ref(), seed);
                if let Some(p) = prev {
                    let nat_diff = i128::from(next.living.saturating_add(moved_out_pop))
                        - i128::from(p.living.saturating_add(arrived_pop));
                    tt.record_pop_diff(&mut next, nat_diff, newcomers);
                }
                tt.live_meta.insert(i, next);
                tt.live_event_cursor.insert(i, cur_cursor);
                let q = &mut self.quarters[i];
                q.now = w.now;
                q.report = rep;
                q.state = State::Open(w);
                all_leaving.append(&mut leaving);
            }
        }

        self.route_leaving(all_leaving);
    }

    /// Routes drained emigrants (`w.leaving`) from Open, demoted, or just-hydrated
    /// quarters to their destinations without dropping households or breaking conservation.
    fn route_leaving(&mut self, all_leaving: Vec<Household>) {
        if all_leaving.is_empty() {
            return;
        }
        self.moves += all_leaving.len() as u64;
        let cur_day = self.now / DAY;
        let homes = match &self.ground {
            Ground::Grown { homes, .. } => *homes,
            Ground::Given(_) => 150,
        };
        for h in all_leaving {
            let from = h.from as usize;
            let to = h.to as usize;
            let moved_pop = h.movers.len() as u64;
            let moved_money: i64 = h.movers.iter().map(|m| m.person.money).sum();
            if matches!(self.quarters[to].state, State::Open(_)) {
                let State::Open(dest_w) = &mut self.quarters[to].state else {
                    unreachable!("checked Open above");
                };
                dest_w.comes_in(h);
                let rep = dest_w.quarter_report();
                let money = dest_w.all_money();
                let living = world_living(dest_w);
                self.quarters[to].report = rep;
                if let Some(tt) = self.two_tier.as_mut()
                    && let Some(meta) = tt.live_meta.get_mut(&to)
                {
                    meta.living = living;
                    meta.total_money_cents = money;
                }
            } else if matches!(self.quarters[to].state, State::Cohort(_)) {
                // Move funds out of `from` into the Cohort destination so global
                // and per-quarter wealth remain strictly conserved.
                let pop_i32 = moved_pop.min(i32::MAX as u64) as i32;
                if let State::Open(src_w) = &mut self.quarters[from].state {
                    let target_src = src_w.all_money().saturating_sub(moved_money);
                    set_world_total_money(src_w, target_src);
                    if let Some(tt) = self.two_tier.as_mut()
                        && let Some(meta) = tt.live_meta.get_mut(&from)
                    {
                        meta.total_money_cents = src_w.all_money();
                    }
                } else if let State::Cohort(src_s) = &mut self.quarters[from].state {
                    // `from` was demoted in the same watch call: keep its Cohort
                    // total conserved with the funds credited to `to`.
                    src_s.total_money_cents = src_s.total_money_cents.saturating_sub(moved_money);
                }
                let tt = self.two_tier.as_mut().expect("checked two_tier");
                if let Some(prev_head) = tt.live_meta.get(&from).map(|m| m.delta_log_head) {
                    let head = tt.push_delta(
                        prev_head,
                        CausalDelta::new(cur_day, DeltaKind::MigrationOut, -pop_i32, -moved_money),
                    );
                    if let Some(meta) = tt.live_meta.get_mut(&from) {
                        meta.delta_log_head = head;
                    }
                } else if let State::Cohort(src_s) = &mut self.quarters[from].state {
                    let prev_head = src_s.delta_log_head;
                    let head = tt.push_delta(
                        prev_head,
                        CausalDelta::new(cur_day, DeltaKind::MigrationOut, -pop_i32, -moved_money),
                    );
                    src_s.delta_log_head = head;
                    // Snapshot folded in `watch_two_tier` step 1 already recorded
                    // `What::MovedAway`; advance its cursor so revisit never replays
                    // a duplicate chronicle event while `hydrate_unfolded_snapshot`
                    // still reconciles `total_money_cents`.
                    if let Some(snap) = tt.snapshots.get_mut(&from)
                        && snap.delta_head == prev_head
                    {
                        snap.delta_head = head;
                    }
                }
                let h_from = h.from;
                let h_to = h.to;
                let dest_worth = self.quarters[to].report.worth;
                let State::Cohort(dest_s) = &mut self.quarters[to].state else {
                    unreachable!("checked Cohort above");
                };
                // Retain the full household in `quarters[to].arrives` so identity,
                // relationships, personal state, and children survive hydration.
                // `dest_s.living` and `dest_s.age_buckets` exclude queued arrivals
                // so `people()`, `conservation_invariants()`, and `watch_two_tier()`
                // account for them exactly once while funds move immediately.
                dest_s.total_money_cents = dest_s.total_money_cents.saturating_add(moved_money);
                let prev_head = dest_s.delta_log_head;
                let head = tt.push_delta(
                    prev_head,
                    CausalDelta::new(cur_day, DeltaKind::MigrationIn, pop_i32, moved_money),
                );
                dest_s.delta_log_head = head;
                let dest_summary = *dest_s;
                self.quarters[to].arrives.push(h);
                let queued_pop = queued_arrives_pop(&self.quarters[to].arrives);
                self.quarters[to].report =
                    cohort_report(&dest_summary, dest_worth, homes, queued_pop);
                tt.migrations.push(MigrationRecord {
                    day: cur_day,
                    from: h_from,
                    to: h_to,
                    count: moved_pop,
                    money_cents: moved_money,
                });
            }
        }
    }

    fn step_cohorts_day(&mut self, target_day: u32) -> Result<(), Box<dyn std::any::Any + Send>> {
        let homes = match &self.ground {
            Ground::Grown { homes, .. } => *homes,
            Ground::Given(_) => 150,
        };
        let target_time = target_day.saturating_mul(DAY);

        // Apply partial-day skip alignments first (deterministic across 1-core and N-core):
        // quarters demoted mid-day advance `day_stamp` without double-stepping a full 24h day.
        if let Some(tt) = self.two_tier.as_mut()
            && !tt.partial_day_skip.is_empty()
        {
            let quarters = &mut self.quarters;
            tt.partial_day_skip.retain(|&qi, &mut skip_day| {
                if skip_day != target_day {
                    return true;
                }
                let q = &mut quarters[qi];
                if let State::Cohort(s) = &mut q.state
                    && s.day_stamp < target_day
                {
                    s.day_stamp = target_day;
                    q.now = q.now.max(target_time);
                    q.report =
                        cohort_report(s, q.report.worth, homes, queued_arrives_pop(&q.arrives));
                }
                false
            });
        }

        let total_quarters = self.quarters.len();
        if total_quarters == 0 {
            if let Some(tt) = self.two_tier.as_mut() {
                tt.cohort_day = target_day;
            }
            return Ok(());
        }
        let workers = resolve_cores(self.cores).min(total_quarters);

        let (total_births, total_deaths) = if workers < 2 || total_quarters < 64 {
            let (deltas, wb, wd) =
                step_cohort_slice(0, &mut self.quarters, target_day, target_time, homes);
            let tt = self.two_tier.as_mut().expect("checked two_tier");
            if !deltas.is_empty() {
                tt.delta_log.reserve(deltas.len());
                tt.delta_prev.reserve(deltas.len());
                for p in deltas {
                    let qi = p.quarter as usize;
                    if let State::Cohort(s) = &mut self.quarters[qi].state {
                        let head = tt.push_delta(s.delta_log_head, p.delta);
                        s.delta_log_head = head;
                    }
                }
            }
            (wb, wd)
        } else {
            // Parallel in-place Tier-1 Cohort stepping over disjoint quarter slices via
            // `std::thread::scope`: zero summary copies, zero `Vec<Vec<_>>` chunk buffers,
            // and deterministic ascending quarter merge order (1-core == N-core bit-exact).
            let chunk_size = total_quarters.div_ceil(workers);
            let chunk_results: Result<
                Vec<(Vec<PendingDelta>, u64, u64)>,
                Box<dyn std::any::Any + Send>,
            > = std::thread::scope(|scope| {
                let mut chunks = self.quarters.chunks_mut(chunk_size);
                let Some(first_slice) = chunks.next() else {
                    return Ok(Vec::new());
                };
                let mut handles = Vec::with_capacity(workers.saturating_sub(1));
                for (i, slice) in chunks.enumerate() {
                    let base = (i + 1) * chunk_size;
                    handles.push(
                        scope.spawn(move || {
                            step_cohort_slice(base, slice, target_day, target_time, homes)
                        }),
                    );
                }
                let first_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    step_cohort_slice(0, first_slice, target_day, target_time, homes)
                }));
                let rest = join_all_scoped(handles);
                let first = first_res?;
                let rest = rest?;
                let mut out = Vec::with_capacity(1 + rest.len());
                out.push(first);
                out.extend(rest);
                Ok(out)
            });
            let chunk_results = chunk_results?;

            let pending_total: usize = chunk_results.iter().map(|(d, _, _)| d.len()).sum();
            let tt = self.two_tier.as_mut().expect("checked two_tier");
            if pending_total > 0 {
                tt.delta_log.reserve(pending_total);
                tt.delta_prev.reserve(pending_total);
            }
            let mut births = 0u64;
            let mut deaths = 0u64;
            for (deltas, wb, wd) in chunk_results {
                births = births.saturating_add(wb);
                deaths = deaths.saturating_add(wd);
                for p in deltas {
                    let qi = p.quarter as usize;
                    if let State::Cohort(s) = &mut self.quarters[qi].state {
                        let head = tt.push_delta(s.delta_log_head, p.delta);
                        s.delta_log_head = head;
                    }
                }
            }
            (births, deaths)
        };

        let tt = self.two_tier.as_mut().expect("checked two_tier");
        tt.total_births = tt.total_births.saturating_add(total_births);
        tt.total_deaths = tt.total_deaths.saturating_add(total_deaths);
        tt.expected_pop = tt
            .expected_pop
            .saturating_add(total_births)
            .saturating_sub(total_deaths);
        tt.cohort_day = target_day;
        Ok(())
    }

    /// Brings some quarters to a time, all at once, then lets people through.
    fn live(&mut self, batch: &[usize], until: impl Fn(usize) -> Time, profile: bool) -> CityProfile {
        let view = Arc::clone(&self.view);
        let (of, ground) = (self.quarters.len(), self.ground.clone());
        let rules = self.rules;
        let self_turbo = self.turbo;
        let resident = self.resident;
        let env_phase_wheel = self.env_phase_wheel;
        let rumor_ring = self.rumor_ring;
        let routine_macros = self.routine_macros;
        let far_wildlife_lod = self.far_wildlife_lod;
        let near: Vec<bool> = self.quarters.iter().map(|q| self.is_near(q)).collect();
        let mut wanted = vec![None; of];
        for &i in batch {
            wanted[i] = Some(until(i));
        }

        struct LiveJob {
            q_idx: usize,
            orig_pos: usize,
            until: Time,
            is_near: bool,
            dirty_land: bool,
            state: State,
            arrives: Vec<Household>,
            outer: bool,
            weight: usize,
        }

        struct LiveOut {
            q_idx: usize,
            orig_pos: usize,
            now: Time,
            report: Report,
            state: State,
            dirty_land: bool,
            leaving: Vec<Household>,
            prof: CityProfile,
        }

        let mut jobs: Vec<LiveJob> = Vec::with_capacity(batch.len());
        for (i, q) in self.quarters.iter_mut().enumerate() {
            let Some(u) = wanted[i] else { continue };
            let weight = match &q.state {
                State::Folded(b) => b.len(),
                State::Resident(w) => w.beings.len().saturating_mul(512),
                State::Open(_) => usize::MAX,
                State::Cohort(_) => 0,
            };
            let was_open = matches!(q.state, State::Open(_));
            let state = std::mem::replace(&mut q.state, State::Folded(Box::default()));
            let arrives = std::mem::take(&mut q.arrives);
            let orig_pos = jobs.len();
            jobs.push(LiveJob {
                q_idx: i,
                orig_pos,
                until: u,
                is_near: near[i],
                dirty_land: q.dirty_land || was_open,
                state,
                arrives,
                outer: ground.is_outer_quarter(i),
                weight,
            });
        }

        // LPT dispatch: schedule outer (wildlife) and largest quarters first so
        // late waves never stall on stragglers; results are merged in `orig_pos` order.
        if jobs.len() > 2 {
            jobs.sort_unstable_by(|a, b| {
                b.outer
                    .cmp(&a.outer)
                    .then_with(|| b.weight.cmp(&a.weight))
                    .then_with(|| a.orig_pos.cmp(&b.orig_pos))
            });
        }

        let wanted_workers = resolve_cores(self.cores).min(jobs.len().max(1));
        if wanted_workers >= 2
            && self
                .pool
                .as_ref()
                .is_none_or(|p| p.max_workers < wanted_workers)
        {
            self.pool = Some(WorkerPool::new(wanted_workers));
        }

        let done: Vec<LiveOut> =
            run_parallel(self.pool.as_mut(), jobs, self.cores, move |mut job| {
                let mut prof = CityProfile::default();
                let mut w = match job.state {
                    State::Open(w) | State::Resident(w) => w,
                    State::Folded(b) => {
                        let t_land = profile.then(Instant::now);
                        let l = ground.land(job.q_idx);
                        if let Some(t) = t_land {
                            prof.land_ns += t.elapsed().as_nanos() as u64;
                        }
                        let (mut w, ut) = with_fold_scratch(|sc| {
                            World::unfold_profiled_with(l, &b, profile, sc)
                        });
                        w.route_table = ground.route_table(job.q_idx, &w.land);
                        prof.inflate_ns += ut.inflate_ns;
                        prof.unfold_post_ns += ut.postcard_ns;
                        prof.unpack_ns += ut.unpack_ns;
                        Box::new(w)
                    }
                    State::Cohort(s) => {
                        let l = ground.land(job.q_idx);
                        let rt = ground.route_table(job.q_idx, &l);
                        let mut w = hydrate_cohort_world(l, rules, &s, None, &[], job.until);
                        w.route_table = rt;
                        Box::new(w)
                    }
                };
                apply_world_accelerators(
                    &mut w,
                    self_turbo,
                    env_phase_wheel,
                    rumor_ring,
                    routine_macros,
                    far_wildlife_lod,
                );
                w.rules = rules;
                w.city = Some(View {
                    here: job.q_idx as u32,
                    all: Arc::clone(&view),
                });
                for h in job.arrives.drain(..) {
                    w.comes_in(h);
                }
                w.prof_on = profile;
                w.adv_prof = AdvProfile::default();
                let t_adv = profile.then(Instant::now);
                w.advance(job.until.saturating_sub(w.now));
                if let Some(t) = t_adv {
                    prof.advance_ns += t.elapsed().as_nanos() as u64;
                    prof.adv.add(w.adv_prof);
                }
                let leaving = std::mem::take(&mut w.leaving);
                let q_now = w.now;
                if !job.is_near && resident {
                    w.watch(None);
                }
                let t_rep = profile.then(Instant::now);
                let report = w.quarter_report();
                if let Some(t) = t_rep {
                    prof.report_ns += t.elapsed().as_nanos() as u64;
                }
                let (state, dirty_land) = if job.is_near {
                    (State::Open(w), job.dirty_land)
                } else if resident {
                    (State::Resident(w), job.dirty_land)
                } else {
                    let (folded, land, ft) =
                        with_fold_scratch(|sc| w.fold_profiled_with(profile, sc));
                    if !job.dirty_land {
                        ground.recycle(job.q_idx, land);
                    }
                    prof.pack_ns += ft.pack_ns;
                    prof.fold_post_ns += ft.postcard_ns;
                    prof.deflate_ns += ft.deflate_ns;
                    prof.plain_bytes += ft.plain_bytes;
                    prof.folded_bytes += ft.folded_bytes;
                    (State::Folded(folded), false)
                };
                prof.quarters += 1;
                LiveOut {
                    q_idx: job.q_idx,
                    orig_pos: job.orig_pos,
                    now: q_now,
                    report,
                    state,
                    dirty_land,
                    leaving,
                    prof,
                }
            });

        let mut ordered: Vec<Option<LiveOut>> = (0..done.len()).map(|_| None).collect();
        for out in done {
            let pos = out.orig_pos;
            ordered[pos] = Some(out);
        }

        let mut total = CityProfile::default();
        let mut gone: Vec<Household> = Vec::new();
        for out in ordered.into_iter().flatten() {
            let q = &mut self.quarters[out.q_idx];
            q.now = out.now;
            q.report = out.report;
            q.state = out.state;
            q.dirty_land = out.dirty_land;
            if profile {
                total.add(out.prof);
            }
            let mut l = out.leaving;
            gone.append(&mut l);
        }
        self.moves += gone.len() as u64;
        for h in gone {
            self.quarters[h.to as usize].arrives.push(h);
        }
        if batch.len() * 4 > of || self.now.is_multiple_of(HOUR) {
            self.view = Arc::new(self.quarters.iter().map(|q| q.report).collect());
        }
        total
    }

    /// Cents in the whole city and what it owes the rest of the country. It never
    /// changes, whoever moves where.
    pub fn all_money(&self) -> i64 {
        let mut total = 0i128;
        for (i, q) in self.quarters.iter().enumerate() {
            total += i128::from(match &q.state {
                State::Open(w) | State::Resident(w) => w.all_money(),
                State::Cohort(s) => s.total_money_cents,
                State::Folded(_) => self.read(i).all_money(),
            });
        }
        total.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inner::{Habit, Mark, Memory, Source, Word};
    use crate::living::circles::Secret;
    use crate::living::land::PlaceKind;
    use crate::living::trust::{Pledge, Vow};
    use crate::living::ways::{Injury, Wound};

    #[test]
    fn comes_in_preserves_valid_identity_and_drops_invalid_refs() {
        let mut w0 = World::small(1);
        let mut w1 = World::small(2);
        w0.advance(2 * DAY);
        w1.advance(2 * DAY);
        let money_before = w0.all_money() + w1.all_money();
        let (a, b) = w0.couples()[0];
        let home = w0.who(a).home;
        w0.who_mut(b).home = home;
        let outsider = (0..w0.beings.len() as Id)
            .find(|&i| i != a && i != b && w0.is_person(i))
            .unwrap();
        let now = w0.now;
        {
            let p = w0.who_mut(a);
            p.ties.clear();
            p.ties.push(Tie {
                who: b,
                like: 0.87,
                known: 0.95,
                spark: 0.8,
                friends: true,
                trust: 0.91,
                owes: 1234,
                sore: 5,
                because: 7,
                met: now,
                fought: 0,
                ..Tie::default()
            });
            p.ties.push(Tie {
                who: outsider,
                like: 0.5,
                ..Tie::default()
            });
            p.sync_tie_cache();
            p.injuries.push(Injury {
                bad: 0.4,
                stays: 0.4,
                ..Injury::new(Wound::BrokenAnkle, true, now, 9)
            });
            p.memories.list.push(Memory {
                event: 9,
                feel: -0.7,
                strength: 0.79,
                when: now as f64,
            });
            p.memories.marks.push(Mark {
                event: 9,
                feel: 0.8,
                when: now as f64,
                back: now as f64,
            });
            p.memories.marks.push(Mark {
                event: 9,
                feel: -0.8,
                when: now as f64,
                back: now as f64,
            });
            p.invalidate_mood();
            p.vows.clear();
            p.vows.push(Vow {
                to: b,
                what: Pledge::PayBack,
                by: now + DAY,
                came: false,
                said: 9,
            });
            p.vows.push(Vow {
                to: b,
                what: Pledge::Meet(0),
                by: now + DAY,
                came: false,
                said: 9,
            });
            p.hearsay.list.push(Word {
                event: 9,
                about: b,
                worth: 0.5,
                source: Source::Saw,
                passed: 0,
                when: now as f64,
            });
            p.habits.list.push(Habit {
                part: 0,
                task: 1,
                place: 2,
                worth: 0.8,
                times: 5,
            });
            p.circles.push(0);
            p.secrets.push(Secret { event: 9, of: b });
        }
        let prev_len = w1.beings.len() as Id;
        w0.move_out(a, 1, Push::Up, 0);
        let house = w0.leaving.pop().expect("household left");
        w1.comes_in(house);
        let (a2, b2) = (prev_len, prev_len + 1);
        assert_eq!(w1.partner(a2), Some(b2));
        assert_eq!(w1.partner(b2), Some(a2));
        let p = w1.who(a2);
        assert_eq!(p.ties.len(), 1);
        let t = p.ties[0];
        assert_eq!(t.who, b2);
        assert!((t.like - 0.87).abs() < 1e-6);
        assert!((t.trust - 0.91).abs() < 1e-6);
        assert!(t.friends);
        assert_eq!((t.owes, t.sore, t.because), (1234, 0, 0));
        assert_eq!(p.injuries.len(), 1);
        assert_eq!(
            (p.injuries[0].what, p.injuries[0].event),
            (Wound::BrokenAnkle, 0)
        );
        assert!(
            p.memories
                .list
                .iter()
                .any(|m| m.event == 0 && (m.feel - -0.7).abs() < 1e-6)
        );
        assert_eq!(p.memories.marks.len(), 1);
        assert!(p.memories.marks[0].feel > 0.0 && p.memories.marks[0].event == 0);
        assert_eq!(p.vows.len(), 1);
        assert_eq!(
            (p.vows[0].to, p.vows[0].what, p.vows[0].said),
            (b2, Pledge::PayBack, 0)
        );
        assert!(p.hearsay.list.is_empty());
        assert!(p.habits.list.is_empty());
        assert!(p.circles.is_empty());
        assert!(p.secrets.is_empty());
        // Migrated event==0 memory timestamp survives fold/unfold.
        let land1 = w1.land.clone();
        let unfolded = World::unfold(land1, &w1.clone().fold());
        let mem = unfolded
            .who(a2)
            .memories
            .list
            .iter()
            .find(|m| m.event == 0)
            .expect("kept");
        assert!(mem.when > 0.0);
        assert_eq!(w0.all_money() + w1.all_money(), money_before);
    }

    #[test]
    fn worker_pool_clean_shutdown_deterministic_order_and_panic_safety() {
        let mut pool = WorkerPool::new(4);
        for len in [0usize, 1, 2, 7, 64] {
            for workers in [1usize, 2, 4] {
                let input: Vec<usize> = (0..len).collect();
                let out = pool.map(input, workers, |x| x.wrapping_mul(37).wrapping_add(11));
                let expected: Vec<usize> = (0..len)
                    .map(|x| x.wrapping_mul(37).wrapping_add(11))
                    .collect();
                assert_eq!(out, expected, "order mismatch for len={len} workers={workers}");
            }
        }
        // Panic inside a worker must neither deadlock nor poison subsequent batches.
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.map((0..16usize).collect(), 4, |x| {
                if x == 9 {
                    panic!("deliberate worker fault");
                }
                x * 2
            })
        }));
        assert!(panicked.is_err(), "panic must propagate to caller");

        // Pool remains healthy after caught panic and shuts down cleanly on Drop.
        let after = pool.map((0..12usize).collect(), 4, |x| x + 100);
        let expected_after: Vec<usize> = (100..112usize).collect();
        assert_eq!(after, expected_after);
        drop(pool);
    }

    #[test]
    fn resident_watch_none_releases_street_watch_and_cars() {
        let mut c = City::new(2, 9, 42);
        assert!(c.pool.is_none(), "City::found must not retain idle pool threads");
        c.set_resident(true);
        c.cores = 1;
        c.rules.pace = 24.0;
        c.advance(2 * DAY + 7 * HOUR + 30 * MINUTE);
        assert!(c.pool.is_none(), "cores=1 must keep pool uninitialized");

        let at = c.quarters[4].centre;
        c.watch(Some((at, 300.0)));
        assert!(c.open(4).is_some());
        let mut saw_car = false;
        for _ in 0..1800 {
            c.advance(1);
            if let Some(w) = c.open(4)
                && !w.street.cars.is_empty()
            {
                saw_car = true;
                break;
            }
        }
        assert!(saw_car, "expected watched quarter to acquire at least one street car");

        c.watch(None);
        assert!(c.open(4).is_none());
        let w = c.read(4);
        assert!(
            w.street.watch.is_none(),
            "resident quarter must clear street.watch after City::watch(None)"
        );
        assert!(
            w.street.cars.is_empty(),
            "resident quarter must release street.cars after City::watch(None), got {}",
            w.street.cars.len()
        );
    }

    #[test]
    fn mutating_open_quarter_land_does_not_poison_sibling_quarter() {
        let mut c = City::new(5, 64, 42);
        c.set_resident(false);
        c.cores = 1;
        let expected_name = c.read(24).land.places[0].name.clone();
        let expected_limit = c.read(24).land.roads[0].limit;

        let at = c.quarters[0].centre;
        c.watch(Some((at, 0.0)));
        {
            let w0 = c.open(0).expect("quarter 0 open");
            w0.land.places[0].name = "POISONED_BY_QUARTER_0".into();
            w0.land.roads[0].limit = 0.5;
        }
        c.watch(None);

        let q24 = c.read(24);
        assert_eq!(
            q24.land.places[0].name, expected_name,
            "mutating open quarter 0 must never poison sibling quarter 24"
        );
        assert_eq!(
            q24.land.roads[0].limit.to_bits(),
            expected_limit.to_bits(),
            "mutating open quarter 0 roads must never poison sibling quarter 24"
        );

        // Also verify resident -> evict_resident respects dirty_land.
        c.set_resident(true);
        c.watch(Some((at, 0.0)));
        {
            let w0 = c.open(0).expect("quarter 0 open");
            w0.land.places[0].name = "POISONED_RESIDENT_0".into();
        }
        c.watch(None);
        let _ = c.evict_resident();
        assert_eq!(
            c.read(24).land.places[0].name,
            expected_name,
            "evicting mutated resident quarter 0 must not poison sibling quarter 24"
        );
    }

    #[test]
    fn land_recycle_and_resident_cache_preserve_determinism_and_conservation() {
        // Recycled Land + persistent pool matches single-core folded City bit-for-bit.
        let run_folded = |cores: usize| {
            let mut c = City::new(11, 16, 48);
            c.set_resident(false);
            c.cores = cores;
            c.advance(3 * DAY);
            let decs: Vec<u64> = (0..16).map(|i| c.read(i).tally.decisions).collect();
            (c.people(), c.moves, c.all_money(), c.bytes(), decs)
        };
        let f1 = run_folded(1);
        let f4 = run_folded(4);
        assert_eq!(f1, f4, "recycled Land + persistent pool must be bit-exact across cores");

        // Lossless resident cache conserves exact money, matches across 1 vs 4 cores,
        // supports open/watch/read transitions, and evicts cleanly to cold ELZ1.
        let run_resident = |cores: usize| {
            let mut c = City::new(11, 16, 48);
            let m0 = c.all_money();
            c.set_resident(true);
            c.cores = cores;
            c.advance(2 * DAY);
            let at = c.quarters[3].centre;
            c.watch(Some((at, 0.0)));
            assert!(c.open(3).is_some());
            assert!(c.open(7).is_none());
            c.advance(2 * HOUR);
            c.watch(None);
            assert!(c.open(3).is_none());
            c.advance(DAY);
            assert_eq!(c.all_money(), m0, "resident mode must conserve exact money");
            let decs: Vec<u64> = (0..16).map(|i| c.read(i).tally.decisions).collect();
            let cold = c.evict_resident();
            assert!(cold > 0 && cold < 1000 * c.people(), "cold bytes={cold}");
            assert_eq!(c.all_money(), m0, "evict_resident must conserve exact money");
            (c.people(), c.moves, c.all_money(), decs)
        };
        let r1 = run_resident(1);
        let r4 = run_resident(4);
        assert_eq!(r1, r4, "resident mode must be deterministic across cores");
        // Population sanity vs folded mode (same seed, zero lost households).
        assert!(
            r1.0.abs_diff(f1.0) * 100 <= f1.0.max(1) * 5,
            "resident pop {} diverged unexpectedly from folded pop {}",
            r1.0,
            f1.0
        );
    }

    #[test]
    fn spiral_closed_form_matches_iterative_for_100k() {
        let (mut x, mut y, mut dx, mut dy) = (0i32, 0i32, 1i32, 0i32);
        let (mut run, mut left, mut turns) = (1i32, 1i32, 0i32);
        for i in 0..100_000usize {
            assert_eq!(spiral(i), (x, y), "spiral mismatch at i={i}");
            (x, y, left) = (x + dx, y + dy, left - 1);
            if left == 0 {
                (dx, dy, turns) = (-dy, dx, turns + 1);
                run += i32::from(turns % 2 == 0);
                left = run;
            }
        }
    }

    #[test]
    fn two_tier_1m_city_watch_conservation_revisit_and_determinism() {
        let mut c = City::two_tier(1, 1_000_000, 150);
        assert!(c.is_two_tier());
        assert_eq!(c.people(), 1_000_000);
        let init = c.conservation_invariants();
        assert!(init.is_exact(), "init conservation failed: {init:?}");
        let money0 = c.all_money();
        assert_eq!(money0, init.expected_money_cents);

        // Watch 4 central quarters (`0, 1, 2, 3`).
        let mid = (c.quarters[0].centre + c.quarters[2].centre) * 0.5;
        c.watch(Some((mid, 1.0)));
        assert_eq!(c.open_quarters(), 4);
        assert_eq!(c.cohort_quarters(), c.quarters.len() - 4);
        assert!(c.open(0).is_some());
        assert!(c.open(1).is_some());
        assert!(c.open(2).is_some());
        assert!(c.open(3).is_some());
        assert!(c.open(4).is_none());
        assert!(c.open(0).unwrap().is_turbo());

        // Advance 1 day and check exact conservation + Tier-1 RAM < 5 B/person.
        c.advance(DAY);
        let chk1 = c.conservation_invariants();
        assert!(chk1.is_exact(), "day 1 drift: {chk1:?}");
        assert_eq!(c.all_money(), money0);
        assert_eq!(c.people() as u64, chk1.total_living);
        let bpp = c.tier1_bytes() as f64 / chk1.total_living.max(1) as f64;
        assert!(
            bpp < 5.0,
            "Tier-1 RAM must stay < 5 B/person, got {bpp:.2} B/person"
        );
        // `City::seen` and `City::read` remain seamlessly consistent.
        let _seen = c.seen(mid, 250.0);
        let cold_read = c.read(100);
        let State::Cohort(s100) = c.quarters[100].state else {
            unreachable!("quarter 100 should be Cohort");
        };
        assert_eq!(world_living(&cold_read), s100.living);
        assert_eq!(cold_read.all_money(), s100.total_money_cents);

        // Capture citizen identities, ties, chronicle, and wealth for quarter 0 before departing.
        let before_q0 = {
            let w0 = c.open(0).expect("quarter 0 open");
            let people: Vec<_> = w0
                .people
                .iter()
                .map(|&id| {
                    let p = w0.who(id);
                    let ties: Vec<_> = p.ties.iter().map(|t| t.who).collect();
                    (id, w0.beings[id as usize].name.clone(), p.money, ties)
                })
                .collect();
            let ev_count = w0.book.events.len();
            let max_when = w0.book.events.iter().map(|e| e.when).max().unwrap_or(0);
            (w0.all_money(), people, ev_count, max_when)
        };

        // Move watch far away (demoting 0..=3 -> Cohort with lossless snapshots) and advance 3 days.
        let far_pos = c.quarters[50].centre;
        c.watch(Some((far_pos, 0.0)));
        assert!(c.open(0).is_none());
        assert!(c.open(50).is_some());
        assert!(c.conservation_invariants().is_exact());
        c.advance(3 * DAY);
        let chk4 = c.conservation_invariants();
        assert!(chk4.is_exact(), "day 4 drift: {chk4:?}");
        assert_eq!(c.all_money(), money0);

        // Return to quarter 0 and verify preserved citizen identities, ties, chronicle, wealth,
        // and monotonic alarms/felt cursors.
        c.watch(Some((mid, 1.0)));
        assert_eq!(c.open_quarters(), 4);
        let city_now = c.now;
        {
            let w0 = c.open(0).expect("quarter 0 re-opened");
            assert!(w0.now >= city_now, "revisited world clock rewound");
            assert_eq!(w0.all_money(), before_q0.0, "revisited quarter wealth drifted");
            assert!(
                w0.book.events.len() >= before_q0.2,
                "chronicle lost events across demote/revisit"
            );
            for ev in w0.book.events.iter().skip(before_q0.2) {
                assert!(
                    ev.when >= before_q0.3,
                    "replayed chronicle timestamp {} < {}",
                    ev.when,
                    before_q0.3
                );
            }
            // All surviving original citizens keep identical IDs, names, wealth, and tie targets.
            let surviving = before_q0.1.len().min(w0.people.len());
            let mut preserved = 0usize;
            for (orig_id, orig_name, orig_money, orig_ties) in &before_q0.1 {
                if (*orig_id as usize) < w0.beings.len()
                    && w0.beings[*orig_id as usize].alive
                    && w0.is_person(*orig_id)
                {
                    assert_eq!(&w0.beings[*orig_id as usize].name, orig_name);
                    assert_eq!(w0.who(*orig_id).money, *orig_money);
                    let cur_ties: Vec<_> = w0.who(*orig_id).ties.iter().map(|t| t.who).collect();
                    assert_eq!(&cur_ties, orig_ties);
                    let felt = w0.beings[*orig_id as usize].felt;
                    assert!(
                        city_now.saturating_sub(felt) <= DAY,
                        "revisited being {orig_id} felt cursor {felt} lagged behind {city_now}"
                    );
                    preserved += 1;
                }
            }
            assert!(
                preserved * 10 >= surviving * 9,
                "expected surviving citizens preserved: {preserved} / {surviving}"
            );
            // Alarms and subsequent advance are strictly monotonic.
            if let Some(wheel) = w0.phase_wheel.as_ref() {
                assert!(
                    wheel.now_s() >= f64::from(city_now),
                    "PhaseWheel rewound below {city_now}"
                );
            }
            let prev_max = w0.book.events.iter().map(|e| e.when).max().unwrap_or(0);
            let prev_len = w0.book.events.len();
            w0.advance(HOUR);
            for ev in w0.book.events.iter().skip(prev_len) {
                assert!(ev.when >= prev_max, "post-revisit event regressed");
            }
        }
        assert_eq!(c.all_money(), money0);

        // 1-core == N-core deterministic hash parity on two-tier City (watch + advance + demote).
        let run_det = |cores: usize| {
            let mut city = City::two_tier(77, 120_000, 150);
            city.cores = cores;
            let center = (city.quarters[0].centre + city.quarters[2].centre) * 0.5;
            city.watch(Some((center, 1.0)));
            city.advance(2 * DAY);
            city.watch(None);
            city.advance(2 * DAY);
            city.watch(Some((center, 1.0)));
            city.advance(DAY);
            let chk = city.conservation_invariants();
            assert!(chk.is_exact(), "cores={cores} conservation drift: {chk:?}");
            (city.state_hash(), chk.total_living, chk.total_money_cents)
        };
        let d1 = run_det(1);
        let d4 = run_det(4);
        assert_eq!(d1, d4, "two-tier City must be bit-exact across 1 vs 4 cores");
    }

    #[test]
    fn two_tier_watch_none_fires_on_demote_and_dirty_land_never_leaks() {
        let mut c = City::two_tier(2, 25_000, 150);
        c.cores = 1;
        c.rules.pace = 24.0;
        let expected_name = c.read(24).land.places[0].name.clone();
        let expected_limit = c.read(24).land.roads[0].limit;

        let at = c.quarters[0].centre;
        c.watch(Some((at, 0.0)));
        assert_eq!(c.open_quarters(), 1);
        assert!(c.open(0).is_some());
        // Warm up to Day 2 morning rush hour with street watch off, then enable watch to acquire cars.
        c.open(0).unwrap().watch(None);
        c.advance(2 * DAY + 7 * HOUR + 30 * MINUTE);
        c.watch(Some((at, 400.0)));
        assert!(c.open(0).unwrap().street.watch.is_some());
        let mut saw_car = false;
        for _ in 0..1800 {
            c.advance(1);
            if let Some(w) = c.open(0)
                && !w.street.cars.is_empty()
            {
                saw_car = true;
                break;
            }
        }
        assert!(saw_car, "watched two-tier quarter should acquire street cars");

        // Mutate open quarter 0's Land so `dirty_land` is triggered.
        {
            let w0 = c.open(0).expect("quarter 0 open");
            w0.land.places[0].name = "POISONED_TWO_TIER_Q0".into();
            w0.land.roads[0].limit = 0.25;
        }
        assert!(c.quarters[0].dirty_land);

        // Demote Open -> Cohort: `w.watch(None)` must fire and `dirty_land` must reset without leaking.
        c.watch(None);
        assert!(c.open(0).is_none());
        assert!(!c.quarters[0].dirty_land, "dirty_land must clear on Open -> Cohort");
        let r0 = c.read(0);
        assert!(
            r0.street.watch.is_none(),
            "w.watch(None) must clear street.watch on Open -> Cohort"
        );
        assert!(
            r0.street.cars.is_empty(),
            "w.watch(None) must release street.cars on Open -> Cohort"
        );

        let r24 = c.read(24);
        assert_eq!(
            r24.land.places[0].name, expected_name,
            "mutated two-tier quarter 0 must never poison sibling quarter 24"
        );
        assert_eq!(
            r24.land.roads[0].limit.to_bits(),
            expected_limit.to_bits(),
            "mutated two-tier quarter 0 roads must never poison sibling quarter 24"
        );
    }

    #[test]
    fn opt_in_turbo_accelerators_individually_and_combined_conserve_money_and_speedup() {
        let run_mode = |rumor: bool, macro_on: bool, wildlife: bool| {
            let mut c = City::new(1, 16, 150);
            c.set_resident(true);
            c.cores = 4;
            if rumor {
                c.enable_rumor_ring();
            }
            if macro_on {
                c.enable_routine_macros();
            }
            if wildlife {
                c.enable_far_wildlife_lod();
            }
            let m0 = c.all_money();
            let p0 = c.people();
            let t0 = Instant::now();
            c.advance(4 * DAY);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(
                c.all_money(),
                m0,
                "money drift for rumor={rumor} macro={macro_on} wildlife={wildlife}"
            );
            let p1 = c.people();
            assert!(
                p1 * 100 >= p0 * 95 && p1 * 100 <= p0 * 110,
                "living_ok population drift: {p0} -> {p1}"
            );
            let mut total_dec = 0u64;
            for i in 0..16 {
                let w = c.read(i);
                total_dec += w.tally.decisions;
                for (eid, ev) in w.book.events.numbered().skip(1) {
                    assert!(
                        ev.cause < eid,
                        "causal order violated in q={i} ev={eid} cause={}",
                        ev.cause
                    );
                }
            }
            (elapsed_ms, total_dec, p1)
        };

        let (base_ms, base_dec, _) = run_mode(false, false, false);
        let (rumor_ms, _, _) = run_mode(true, false, false);
        let (macro_ms, macro_dec, _) = run_mode(false, true, false);
        let (wild_ms, wild_dec, _) = run_mode(false, false, true);
        let (all_ms, all_dec, _) = run_mode(true, true, true);

        println!(
            "[E2 16x150x4] base={base_ms:.1}ms ({base_dec} dec) | rumor={rumor_ms:.1}ms | macro={macro_ms:.1}ms ({macro_dec} dec) | wildlife={wild_ms:.1}ms ({wild_dec} dec) | all3={all_ms:.1}ms ({all_dec} dec)"
        );
        // Deterministic decision reduction guarantees independent of host load:
        assert!(
            macro_dec * 2 < base_dec,
            "FP_ERIS_MACRO=1 must cut decisions >2x: base={base_dec} macro={macro_dec}"
        );
        assert!(
            wild_dec < base_dec,
            "FP_ERIS_FAR_WILDLIFE=1 must cut animal decisions: base={base_dec} wild={wild_dec}"
        );
        assert!(
            all_dec * 5 < base_dec * 2,
            "combined accelerators must cut total decisions >2.5x: base={base_dec} all={all_dec}"
        );

        // Verify rumor ring specifically replaces pairwise gossip and stays deterministic.
        let run_rumor_world = || {
            let mut w = World::small(17);
            w.enable_rumor_ring();
            assert!(w.is_rumor_ring_enabled());
            let m0 = w.all_money();
            w.advance(3 * DAY);
            assert_eq!(w.all_money(), m0);
            (w.rumor_stats(), w.book.events.len(), w.tally.decisions)
        };
        let rw1 = run_rumor_world();
        let rw2 = run_rumor_world();
        assert_eq!(rw1, rw2, "rumor ring mode must be deterministic");
        assert!(rw1.0.0 > 0, "rumor ring must post venue rumors");
        assert!(rw1.0.1 > 0, "rumor ring must deliver rumors to patrons");
    }

    fn audit_world_referential_integrity(w: &World, label: &str) {
        let mut dead_partners = 0usize;
        let mut dead_owners = 0usize;
        let mut dead_drivers = 0usize;
        let mut corpse_couples = 0usize;
        for &id in &w.people {
            if !w.beings[id as usize].alive {
                continue;
            }
            if let Some(partner) = w.who(id).heart.partner
                && !w.beings[partner as usize].alive
            {
                dead_partners += 1;
            }
            if let Some(d) = w.who(id).heart.date
                && !w.beings[d.with as usize].alive
            {
                dead_partners += 1;
            }
        }
        for (a, b) in w.couples() {
            if !w.beings[a as usize].alive || !w.beings[b as usize].alive {
                corpse_couples += 1;
            }
        }
        for b in &w.beings {
            if b.alive
                && let Some(owner) = b.owner
                && !w.beings[owner as usize].alive
            {
                dead_owners += 1;
            }
        }
        for town_drivers in &w.driving {
            for &id in town_drivers {
                if !w.beings[id as usize].alive {
                    dead_drivers += 1;
                }
            }
        }
        assert_eq!(dead_partners, 0, "{label}: dead_partners={dead_partners}");
        assert_eq!(dead_owners, 0, "{label}: dead_owners={dead_owners}");
        assert_eq!(dead_drivers, 0, "{label}: dead_drivers={dead_drivers}");
        assert_eq!(corpse_couples, 0, "{label}: corpse_couples={corpse_couples}");
    }

    #[test]
    fn p0_1_remove_one_person_and_cold_hydration_preserve_referential_integrity() {
        // Case A: heavy pruning on small population target (50 people in 150-home quarter).
        let mut small = City::two_tier(1, 50, 150);
        small.cores = 1;
        let q0 = small.quarters[0].centre;
        small.watch(Some((q0, 0.0)));
        audit_world_referential_integrity(small.open(0).unwrap(), "cold(50,150)");
        small.advance(14 * DAY);
        audit_world_referential_integrity(small.open(0).unwrap(), "after14d(50,150)");
        assert!(small.conservation_invariants().is_exact());

        // Case B: standard 60,000-citizen city cold hydration + 30d Cohort step + revisit.
        let mut big = City::two_tier(7, 60_000, 150);
        big.cores = 2;
        let q0_big = big.quarters[0].centre;
        big.watch(Some((q0_big, 0.0)));
        audit_world_referential_integrity(big.open(0).unwrap(), "cold(60000,150)");
        big.advance(DAY);
        big.watch(None);
        big.advance(30 * DAY);
        big.watch(Some((q0_big, 0.0)));
        audit_world_referential_integrity(big.open(0).unwrap(), "revisit30d(60000,150)");
        assert!(big.conservation_invariants().is_exact());
    }

    #[test]
    fn p0_2_and_p2_2_macro_mode_bounds_missed_work_fired_hunger_patrol_and_grime_clear() {
        use crate::living::stuff::{Smear, Stuff};
        use crate::living::wheel::RoutineTemplate8;

        // Midnight shift wrap: Monday 00:00 shift -> 23:30 lead fires on Sunday (bit 6).
        let midnight_job = Job {
            place: 0,
            trade: Trade::ALL[0],
            start: 0,
            hours: 8,
            days: 0b000_0001, // Monday only
            holder: None,
            settled: 0,
        };
        let rt = RoutineTemplate8::from_job_with_lead(&midnight_job);
        assert_eq!(rt.shift_start_u8, 235);
        assert_eq!(
            rt.shift_days_mask, 0b100_0000,
            "midnight Monday job lead must rotate to Sunday (bit 6)"
        );

        // Multi-seed 21-day Stock vs FP_ERIS_MACRO=1 invariant comparison.
        let run_21d = |macro_on: bool| {
            let (mut missed, mut fired, mut arrested, mut stood_up, mut went_hungry, mut crimes, mut cases_tot) =
                (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
            let mut max_hunger = 0.0f32;
            let mut total_dec = 0u64;
            for seed in [1u64, 2, 3, 4] {
                let mut w = World::small(seed);
                if macro_on {
                    w.enable_routine_macros();
                }
                let m0 = w.all_money();
                w.advance(21 * DAY);
                assert_eq!(w.all_money(), m0, "macro={macro_on} seed={seed} money drift");
                total_dec += w.tally.decisions;
                cases_tot += w.cases.len();
                for ev in w.book.events.iter() {
                    match ev.what {
                        What::MissedWork => missed += 1,
                        What::Fired => fired += 1,
                        What::Arrested => arrested += 1,
                        What::StoodUp => stood_up += 1,
                        What::WentHungry => went_hungry += 1,
                        What::Stole | What::Burgled | What::Mugged => crimes += 1,
                        _ => {}
                    }
                }
                for &id in &w.people {
                    let b = &w.beings[id as usize];
                    if b.alive {
                        max_hunger = max_hunger.max(b.hunger);
                    }
                }
            }
            (missed, fired, arrested, stood_up, went_hungry, max_hunger, total_dec, crimes, cases_tot)
        };
        let base = run_21d(false);
        let mac = run_21d(true);
        println!(
            "[P0-2 4x21d] base=(missed={} fired={} crimes={} cases={} arr={} stood={} hung={} max_h={:.2} dec={}) | macro=(missed={} fired={} crimes={} cases={} arr={} stood={} hung={} max_h={:.2} dec={})",
            base.0, base.1, base.7, base.8, base.2, base.3, base.4, base.5, base.6,
            mac.0, mac.1, mac.7, mac.8, mac.2, mac.3, mac.4, mac.5, mac.6
        );
        assert!(
            mac.0 <= base.0.saturating_mul(4).max(120),
            "MissedWork exploded under FP_ERIS_MACRO=1: base={} macro={}",
            base.0,
            mac.0
        );
        assert!(
            mac.1 <= base.1.saturating_mul(5).max(40),
            "Fired exploded under FP_ERIS_MACRO=1: base={} macro={}",
            base.1,
            mac.1
        );
        // Verify police patrol round durations never freeze (>60m) and arrest clearance stays high.
        let mut max_patrol_dur = 0u32;
        {
            let mut wp = World::small(1);
            wp.enable_routine_macros();
            for _ in 0..(5 * 24) {
                wp.advance(HOUR);
                for &id in &wp.people {
                    let b = &wp.beings[id as usize];
                    if b.alive && b.act == Act::Patrol {
                        max_patrol_dur = max_patrol_dur.max(b.until.saturating_sub(b.since));
                    }
                }
            }
        }
        assert!(
            max_patrol_dur <= 60 * MINUTE,
            "Act::Patrol must never freeze past 60m under FP_ERIS_MACRO=1: max={}m",
            max_patrol_dur / MINUTE
        );
        assert!(
            mac.2 >= 10 && mac.2 * 10 >= mac.8 * 6,
            "Police arrest clearance collapsed under FP_ERIS_MACRO=1: cases={} arrested={} (base={}/{})",
            mac.8,
            mac.2,
            base.2,
            base.8
        );
        assert!(
            mac.3 <= base.3.saturating_mul(3).max(20),
            "StoodUp exploded under FP_ERIS_MACRO=1: base={} macro={}",
            base.3,
            mac.3
        );
        assert!(
            mac.5 < 1.15,
            "Starvation stall under FP_ERIS_MACRO=1: max_hunger={:.2}",
            mac.5
        );

        // P2-2: home grime inline reset clears `beings[id].on`.
        let mut w = World::small(11);
        w.enable_routine_macros();
        let pid = w
            .people
            .iter()
            .copied()
            .find(|&id| w.beings[id as usize].alive && w.who(id).home.is_some())
            .expect("person with home");
        let home = w.who(pid).home.unwrap();
        let old_at = w.beings[pid as usize].at;
        w.land.places[old_at as usize].here.retain(|&o| o != pid);
        w.beings[pid as usize].at = home;
        w.beings[pid as usize].trip = None;
        w.land.places[home as usize].here.push(pid);
        w.who_mut(pid).grime = 0.85;
        w.beings[pid as usize].on.push(Smear {
            stuff: Stuff::Oil,
            much: 0.7,
            event: 0,
        });
        w.beings[pid as usize].act = Act::Idle;
        w.beings[pid as usize].until = w.now + 5 * MINUTE;
        w.alarm(pid, w.now + 5 * MINUTE);
        w.advance(10 * MINUTE);
        assert!(
            w.beings[pid as usize].on.is_empty(),
            "P2-2: home grime reset under FP_ERIS_MACRO=1 must clear beings[id].on"
        );
    }

    #[test]
    fn p0_3_rumor_ring_posts_flirt_stole_died_guards_jealousy_and_survives_fold() {
        // 1. Direct `note()` posting for Flirted, Stole, and Died.
        let mut w = World::small(3);
        w.enable_rumor_ring();
        let a = w.people[0];
        let b = w.people[1];
        let place = w
            .land
            .in_town(0, PlaceKind::Bar)
            .next()
            .unwrap_or(w.beings[a as usize].at);
        let p0 = w.rumor_stats().0;
        w.note(What::Flirted, a, Some(b), Some(place), 0, 0);
        let p1 = w.rumor_stats().0;
        assert_eq!(p1, p0 + 1, "note(What::Flirted) must post to rumor_board");
        w.note(What::Stole, a, None, Some(place), 0, 100);
        let p2 = w.rumor_stats().0;
        assert_eq!(p2, p1 + 1, "note(What::Stole) must post to rumor_board");
        w.note(What::Died, b, None, Some(place), 0, 0);
        let p3 = w.rumor_stats().0;
        assert_eq!(p3, p2 + 1, "note(What::Died) must post to rumor_board");

        // 2. Duplicate-jealousy guard on repeat meetings with same Flirted rumor.
        let mut wj = World::small(5);
        wj.enable_rumor_ring();
        let (partner_a, partner_b) = wj.couples().into_iter().next().expect("a couple");
        let teller = wj
            .people
            .iter()
            .copied()
            .find(|&id| id != partner_a && id != partner_b && wj.beings[id as usize].alive)
            .expect("third person teller");
        let other = wj
            .people
            .iter()
            .copied()
            .find(|&id| {
                id != partner_a
                    && id != partner_b
                    && id != teller
                    && wj.beings[id as usize].alive
            })
            .expect("fourth person");
        let venue = wj
            .land
            .in_town(0, PlaceKind::Bar)
            .next()
            .unwrap_or(0);
        let flirt_ev = wj.note(What::Flirted, partner_b, Some(other), Some(venue), 0, 0);
        let slot = crate::living::rumor::RumorSlot::from_event(
            flirt_ev,
            What::Flirted,
            wj.now as f32,
            partner_b,
        );
        let need = (teller.max(partner_a) as usize) + 1;
        if wj.patron_rumors.len() < need {
            wj.patron_rumors
                .resize(need, crate::living::rumor::PatronRumorState::default());
        }
        wj.patron_rumors[teller as usize].record_learned_at(
            slot,
            wj.now as f32,
            crate::living::rumor::DEFAULT_HALF_LIFE_S,
        );
        let jealous_for_ev = |world: &World| {
            world
                .book
                .events
                .iter()
                .filter(|e| e.what == What::Jealous && e.who == partner_a && e.cause == flirt_ev)
                .count()
        };
        // Repeated meetings with the same Flirted rumor must fire Jealous at most once.
        {
            wj.who_mut(teller).nature.social = 1.0;
            let pa = wj.who_mut(partner_a);
            pa.hearsay.list.clear();
            pa.heart.jealous = 0.95;
            pa.heart.over = 0;
            pa.heart.sulked = 0;
        }
        for _ in 0..8 {
            let _ = wj.gossip_ring_pair_jealousy(teller, partner_a, 0.6, 0.8, 0.6, 0.8);
        }
        let j1 = jealous_for_ev(&wj);
        assert!(
            wj.who(partner_a).hearsay.knows(flirt_ev).is_some(),
            "gossip_ring_pair_jealousy must record learned Flirted rumor in hearsay"
        );
        // Even if cooldowns are cleared, hearsay/Bloom must prevent duplicate jealousy!
        {
            let pa = wj.who_mut(partner_a);
            pa.heart.over = 0;
            pa.heart.sulked = 0;
        }
        for _ in 0..8 {
            let _ = wj.gossip_ring_pair_jealousy(teller, partner_a, 0.6, 0.8, 0.6, 0.8);
        }
        let j2 = jealous_for_ev(&wj);
        assert_eq!(j1, 1, "first meeting must fire Jealous once, got {j1}");
        assert_eq!(
            j2, j1,
            "repeat meeting with same Flirted rumor must never re-fire Jealous ({j1} -> {j2})"
        );

        // 3. Multi-seed 21d Jealous/BrokeUp parity check vs Stock.
        let run_rumor_21d = |rumor_on: bool| {
            let (mut flirted, mut jealous, mut broke_up, mut hearsay_total) =
                (0usize, 0usize, 0usize, 0usize);
            // Over 24 towns the ring makes 2.8 times as many jealous. Four towns are too few to
            // tell that from 3.
            for seed in 1u64..=8 {
                let mut ws = World::small(seed);
                if rumor_on {
                    ws.enable_rumor_ring();
                }
                ws.advance(21 * DAY);
                for ev in ws.book.events.iter() {
                    match ev.what {
                        What::Flirted => flirted += 1,
                        What::Jealous => jealous += 1,
                        What::BrokeUp => broke_up += 1,
                        _ => {}
                    }
                }
                for &id in &ws.people {
                    if ws.beings[id as usize].alive {
                        hearsay_total += ws.who(id).hearsay.list.len();
                    }
                }
            }
            (jealous, broke_up, hearsay_total, flirted)
        };
        let base_r = run_rumor_21d(false);
        let ring_r = run_rumor_21d(true);
        println!(
            "[P0-3 8x21d] base=(flirted={} jealous={} broke_up={} hearsay={}) | ring=(flirted={} jealous={} broke_up={} hearsay={})",
            base_r.3, base_r.0, base_r.1, base_r.2, ring_r.3, ring_r.0, ring_r.1, ring_r.2
        );
        assert!(
            ring_r.0 * 10 >= base_r.0 * 7 && ring_r.0 <= base_r.0.saturating_mul(3).max(30),
            "Jealous out of bounds under FP_ERIS_RUMOR=1: base={} ring={}",
            base_r.0,
            ring_r.0
        );
        assert!(
            ring_r.1 * 10 >= base_r.1 * 6,
            "BrokeUp dropped too far under FP_ERIS_RUMOR=1: base={} ring={}",
            base_r.1,
            ring_r.1
        );

        // 4. Hearsay survives fold/unfold in non-resident City::new.
        let hearsay_city = |rumor_on: bool| {
            let mut c = City::new(1, 2, 48);
            c.cores = 1;
            if rumor_on {
                c.enable_rumor_ring();
            }
            c.advance(4 * DAY);
            (0..2)
                .map(|i| {
                    let wr = c.read(i);
                    wr.people
                        .iter()
                        .filter(|&&id| wr.beings[id as usize].alive)
                        .map(|&id| wr.who(id).hearsay.list.len())
                        .sum::<usize>()
                })
                .sum::<usize>()
        };
        let hs_base = hearsay_city(false);
        let hs_ring = hearsay_city(true);
        println!("[P0-3 fold] base_hearsay={hs_base} ring_hearsay={hs_ring}");
        assert!(
            hs_ring * 2 >= hs_base,
            "Hearsay collapsed across fold/unfold under FP_ERIS_RUMOR=1: base={hs_base} ring={hs_ring}"
        );
    }

    #[test]
    fn p0_4_far_wildlife_lod_grazing_starvation_predation_and_packs() {
        // 1. Un-warmed `Land` with full meadows + empty local tile keeps grazers alive.
        let mut w_unwarmed = World::small(1);
        w_unwarmed.enable_far_wildlife_lod();
        let deer_tiles: Vec<u32> = w_unwarmed
            .beings
            .iter()
            .filter(|b| b.alive && matches!(b.soul, Soul::Animal(Species::Deer)))
            .map(|b| b.at)
            .collect();
        for p in &mut w_unwarmed.land.places {
            if matches!(p.kind, PlaceKind::Meadow | PlaceKind::Woods) {
                p.grass = 120.0;
            }
        }
        for pl in deer_tiles {
            w_unwarmed.land.places[pl as usize].grass = 0.0;
        }
        w_unwarmed.advance(25 * DAY);
        let deer_alive = w_unwarmed
            .beings
            .iter()
            .filter(|b| b.alive && matches!(b.soul, Soul::Animal(Species::Deer)))
            .count();
        assert!(
            deer_alive > 0,
            "P0-4: grazers went extinct on un-warmed Land despite full adjacent meadows"
        );

        // 2. Zero-grass causes real grazer starvation (NO phantom-food immortality).
        let c_zero = City::new(1, 16, 150);
        let mut w_zero = c_zero.read(1);
        w_zero.enable_far_wildlife_lod();
        let deer_start = w_zero
            .beings
            .iter()
            .filter(|b| b.alive && matches!(b.soul, Soul::Animal(Species::Deer)))
            .count();
        assert!(deer_start > 0);
        for _ in 0..25 {
            for p in &mut w_zero.land.places {
                p.grass = 0.0;
            }
            w_zero.advance(DAY);
        }
        let deer_end = w_zero
            .beings
            .iter()
            .filter(|b| b.alive && matches!(b.soul, Soul::Animal(Species::Deer)))
            .count();
        assert!(
            deer_end < deer_start,
            "P0-4: grazers stayed immortal on zero grass ({deer_start} -> {deer_end})"
        );

        // 3. Zero-prey causes real predator decline (NO phantom-food immortality).
        let mut w_pred = c_zero.read(1);
        w_pred.enable_far_wildlife_lod();
        let is_pred = |s: Species| matches!(s, Species::Coyote | Species::Puma | Species::Bear);
        for id in 0..w_pred.beings.len() as u32 {
            if let Soul::Animal(sp) = w_pred.beings[id as usize].soul
                && w_pred.beings[id as usize].alive
                && !is_pred(sp)
            {
                w_pred.beings[id as usize].alive = false;
            }
        }
        for p in &mut w_pred.land.places {
            p.small.mice = 0.0;
            p.small.berries = 0.0;
            p.small.fish = 0.0;
            p.scraps = 0.0;
        }
        w_pred.carcasses.clear();
        let pred_start = w_pred
            .beings
            .iter()
            .filter(|b| b.alive && matches!(b.soul, Soul::Animal(sp) if is_pred(sp)))
            .count();
        if pred_start > 0 {
            for _ in 0..45 {
                for p in &mut w_pred.land.places {
                    p.small.mice = 0.0;
                    p.small.berries = 0.0;
                    p.small.fish = 0.0;
                    p.scraps = 0.0;
                }
                w_pred.carcasses.clear();
                w_pred.advance(DAY);
            }
            let pred_end = w_pred
                .beings
                .iter()
                .filter(|b| b.alive && matches!(b.soul, Soul::Animal(sp) if is_pred(sp)))
                .count();
            assert!(
                pred_end < pred_start,
                "P0-4: predators stayed immortal with zero prey ({pred_start} -> {pred_end})"
            );
        }

        // 4. 30-day multi-seed run produces real predation (`Killed > 0`) and packs (`Bonded > 0`).
        let (mut killed, mut bonded) = (0usize, 0usize);
        for seed in [1u64, 2, 3] {
            let mut we = World::small(seed);
            we.enable_far_wildlife_lod();
            we.advance(30 * DAY);
            for ev in we.book.events.iter() {
                match ev.what {
                    What::Killed => killed += 1,
                    What::Bonded => bonded += 1,
                    _ => {}
                }
            }
        }
        println!("[P0-4 3x30d] far_wildlife killed={killed} bonded={bonded}");
        assert!(killed > 0, "P0-4: far wildlife must preserve real predation (Killed > 0)");
        assert!(bonded > 0, "P0-4: far wildlife must preserve pack bonding (Bonded > 0)");
    }

    #[test]
    fn p1_1_p1_2_and_p2_1_no_rewind_midday_phase_and_newcomer_accounting() {
        // P1-1: advancing open(0) ahead of city.now then demoting must never rewind q0.now.
        let mut c1 = City::two_tier(5, 10_000, 150);
        c1.cores = 2;
        let q0 = c1.quarters[0].centre;
        c1.watch(Some((q0, 0.0)));
        c1.open(0).unwrap().advance(2 * DAY);
        let ahead_now = c1.open(0).unwrap().now;
        assert_eq!(ahead_now, 2 * DAY);
        c1.watch(None);
        assert_eq!(c1.quarters[0].now, 2 * DAY);
        c1.advance(DAY);
        assert!(
            c1.quarters[0].now >= 2 * DAY,
            "P1-1: q0.now rewound backwards to {}",
            c1.quarters[0].now
        );
        // Reconcile direct open() mutation cleanly via `reconcile_open`.
        c1.watch(Some((q0, 0.0)));
        c1.open(0).unwrap().person(0, None);
        c1.reconcile_open();
        assert!(c1.conservation_invariants().is_exact());

        // P1-2: mid-day demote skips partial-day double-step and preserves time-of-day phase.
        let run_midday = |cores: usize| {
            let mut c = City::two_tier(19, 25_000, 150);
            c.cores = cores;
            let pos0 = c.quarters[0].centre;
            c.watch(Some((pos0, 0.0)));
            c.advance(12 * HOUR);
            let before_phases: Vec<(Id, Time, Time)> = {
                let w0 = c.open(0).unwrap();
                w0.people
                    .iter()
                    .take(16)
                    .map(|&id| {
                        let b = &w0.beings[id as usize];
                        (id, b.since % DAY, b.until % DAY)
                    })
                    .collect()
            };
            c.watch(None);
            c.advance(3 * DAY);
            assert_eq!(c.now, 3 * DAY + 12 * HOUR);
            c.watch(Some((pos0, 0.0)));
            {
                let w0 = c.open(0).unwrap();
                assert_eq!(w0.now, 3 * DAY + 12 * HOUR);
                let mut matched = 0usize;
                for (id, s_mod, u_mod) in &before_phases {
                    if (*id as usize) < w0.beings.len() && w0.beings[*id as usize].alive {
                        assert_eq!(
                            w0.beings[*id as usize].since % DAY,
                            *s_mod,
                            "P1-2: mid-day revisit shifted activity since phase"
                        );
                        assert_eq!(
                            w0.beings[*id as usize].until % DAY,
                            *u_mod,
                            "P1-2: mid-day revisit shifted activity until phase"
                        );
                        matched += 1;
                    }
                }
                assert!(matched > 0);
            }
            assert!(c.conservation_invariants().is_exact());
            c.state_hash()
        };
        let h1 = run_midday(1);
        let h4 = run_midday(4);
        assert_eq!(h1, h4, "P1-2: mid-day demote/revisit must stay 1c == 4c deterministic");

        // P2-1: 0-population quarter newcomer arrival must NOT misreport births=1.
        let mut c0 = City::two_tier(1, 0, 150);
        c0.cores = 1;
        let q0_zero = c0.quarters[0].centre;
        c0.watch(Some((q0_zero, 0.0)));
        c0.advance(4 * DAY);
        let chk0 = c0.conservation_invariants();
        assert!(chk0.is_exact(), "P2-1: 0-pop conservation failed: {chk0:?}");
        assert_eq!(
            chk0.total_births, 0,
            "P2-1: 0-pop quarter must report births=0, got {:?}",
            chk0
        );
        assert_eq!(
            chk0.total_living, chk0.total_newcomers,
            "P2-1: living in 0-pop quarter must match newcomers: {chk0:?}"
        );
    }

    #[test]
    fn p2_open_to_cohort_migration_preserves_household_and_counts_once() {
        let mut city = City::two_tier(42, 4_000, 150);
        city.cores = 1;
        let q0_centre = city.quarters[0].centre;
        let q1_centre = city.quarters[1].centre;
        city.watch(Some((q0_centre, 0.0)));
        assert!(matches!(city.quarters[0].state, State::Open(_)));
        assert!(matches!(city.quarters[1].state, State::Cohort(_)));

        let total_pop_before = city.people();
        let total_money_before = city.all_money();
        let q1_pop_before = city.quarters[1].report.people as u64;
        let q1_money_before = match city.quarters[1].state {
            State::Cohort(s) => s.total_money_cents,
            _ => unreachable!(),
        };

        let (name_a, name_b, age_a, age_b, money_a, money_b, kid_name) = {
            let w0 = city.open(0).unwrap();
            let (a, b) = w0.couples()[0];
            let home = w0.who(a).home;
            w0.who_mut(b).home = home;
            // Ensure both movers carry positive distinct balances while keeping total conserved.
            let donor = w0
                .people
                .iter()
                .copied()
                .find(|&id| id != a && id != b && w0.who(id).money >= 20_000)
                .unwrap_or(a);
            if donor != a && w0.who(a).money < 1_000 {
                w0.pay(Purse::Person(donor), Purse::Person(a), 10_000);
            }
            if donor != b && w0.who(b).money < 1_000 {
                w0.pay(Purse::Person(donor), Purse::Person(b), 7_500);
            }
            let p_a = w0.who_mut(a);
            p_a.ties.retain(|t| t.who != b);
            p_a.ties.push(Tie {
                who: b,
                like: 0.88,
                known: 0.94,
                trust: 0.91,
                friends: true,
                ..Tie::default()
            });
            p_a.sync_tie_cache();
            // Assign unique names outside the 48x40 FIRST/LAST generator pool so
            // post-hydration lookup cannot collide with an existing resident in q1.
            w0.beings[a as usize].name = "MigrationTest Alpha".to_owned();
            w0.beings[b as usize].name = "MigrationTest Beta".to_owned();
            let now = w0.now;
            let k_idx = w0.child([a, b], now + 10 * crate::living::nature::YEAR * DAY);
            let kid_name = w0.kids[k_idx].name.clone();
            let info = (
                w0.beings[a as usize].name.clone(),
                w0.beings[b as usize].name.clone(),
                w0.who(a).age,
                w0.who(b).age,
                w0.who(a).money,
                w0.who(b).money,
                kid_name,
            );
            w0.move_out(a, 1, Push::Up, 0);
            info
        };
        let moved_money = money_a + money_b;

        city.advance(HOUR);
        assert_eq!(city.quarters[1].arrives.len(), 1, "household must stay queued");
        assert_eq!(
            city.people(),
            total_pop_before,
            "population must be counted once before hydration"
        );
        assert_eq!(
            city.all_money(),
            total_money_before,
            "money must be conserved before hydration"
        );
        assert_eq!(
            city.quarters[1].report.people as u64,
            q1_pop_before + 2,
            "destination report must include queued movers once"
        );
        let q1_money_mid = match city.quarters[1].state {
            State::Cohort(s) => s.total_money_cents,
            _ => unreachable!(),
        };
        assert_eq!(q1_money_mid, q1_money_before + moved_money);
        assert!(city.conservation_invariants().is_exact());

        // Read-only inspection while still Cohort must already expose the migrating household.
        {
            let r1 = city.read(1);
            assert!(r1.beings.iter().any(|b| b.alive && b.name == name_a));
            assert!(r1.beings.iter().any(|b| b.alive && b.name == name_b));
            assert!(r1.kids.iter().any(|k| !k.gone && k.name == kid_name));
            assert_eq!(r1.all_money(), q1_money_mid);
        }

        // Step Cohort to day 1 (exact midnight so hydration does not advance an extra hour).
        city.advance(DAY - HOUR);
        assert_eq!(city.quarters[1].arrives.len(), 1);
        assert!(city.conservation_invariants().is_exact());

        // Hydrate destination and verify exact identity, ties, child, money, and single counting.
        city.watch(Some((q1_centre, 0.0)));
        assert!(city.quarters[1].arrives.is_empty());
        assert!(city.conservation_invariants().is_exact());
        assert_eq!(city.all_money(), total_money_before);
        {
            let w1 = city.open(1).unwrap();
            let id_a = w1
                .people
                .iter()
                .copied()
                .find(|&id| w1.beings[id as usize].alive && w1.beings[id as usize].name == name_a)
                .expect("mover A missing after hydration");
            let id_b = w1
                .people
                .iter()
                .copied()
                .find(|&id| w1.beings[id as usize].alive && w1.beings[id as usize].name == name_b)
                .expect("mover B missing after hydration");
            assert_eq!(w1.partner(id_a), Some(id_b), "couple link lost");
            assert_eq!(w1.partner(id_b), Some(id_a), "reciprocal couple link lost");
            assert_eq!(w1.who(id_a).age, age_a);
            assert_eq!(w1.who(id_b).age, age_b);
            assert_eq!(w1.who(id_a).money, money_a);
            assert_eq!(w1.who(id_b).money, money_b);
            let tie = w1
                .who(id_a)
                .ties
                .iter()
                .find(|t| t.who == id_b)
                .expect("co-mover tie lost");
            assert!(tie.friends && (tie.like - 0.88).abs() < 1e-4 && (tie.trust - 0.91).abs() < 1e-4);
            assert!(
                w1.kids.iter().any(|k| !k.gone && k.name == kid_name && k.with == Some(id_a)),
                "migrating child lost on hydration"
            );
            assert_eq!(w1.all_money(), q1_money_mid);
        }
    }

    #[test]
    fn p2_revisit_after_tier1_year_advances_ages_and_retires_before_summarize() {
        let mut city = City::two_tier(42, 3_000, 150);
        city.cores = 1;
        let q0_centre = city.quarters[0].centre;
        city.watch(Some((q0_centre, 0.0)));

        let mut expected_ages: BTreeMap<Id, u32> = BTreeMap::new();
        let mut tracked_retirees: Vec<(Id, usize)> = Vec::new();
        {
            let w0 = city.open(0).unwrap();
            let alive: Vec<Id> = w0
                .people
                .iter()
                .copied()
                .filter(|&id| w0.beings[id as usize].alive && w0.is_person(id))
                .collect();
            for &id in &alive {
                if let Some(j) = w0.who(id).job {
                    let p = w0.who_mut(id);
                    p.age = 64;
                    p.pension = false;
                    tracked_retirees.push((id, j as usize));
                } else {
                    w0.who_mut(id).age = 59;
                }
                expected_ages.insert(id, w0.who(id).age);
            }
            assert!(
                !tracked_retirees.is_empty(),
                "expected employed citizens to verify retirement transition"
            );
        }
        city.reconcile_open();
        city.watch(None);

        // Step one full Tier-1 cohort year (365 days).
        city.advance(365 * DAY);
        city.watch(Some((q0_centre, 0.0)));

        let mut retired_survivors = 0usize;
        let mut aged_59_survivors = 0usize;
        {
            let w0 = city.open(0).unwrap();
            assert_eq!(w0.now, 365 * DAY);
            for (&id, &age0) in &expected_ages {
                if (id as usize) < w0.beings.len()
                    && w0.beings[id as usize].alive
                    && w0.is_person(id)
                {
                    assert_eq!(
                        w0.who(id).age,
                        age0 + 1,
                        "surviving citizen {id} failed to age across Tier-1 year"
                    );
                    if age0 == 59 {
                        aged_59_survivors += 1;
                    }
                }
            }
            for &(id, job_idx) in &tracked_retirees {
                if (id as usize) < w0.beings.len()
                    && w0.beings[id as usize].alive
                    && w0.is_person(id)
                {
                    assert!(
                        w0.who(id).pension,
                        "retiring citizen {id} missing pension after Tier-1 year"
                    );
                    assert_eq!(
                        w0.who(id).job,
                        None,
                        "retiring citizen {id} kept job after Tier-1 year"
                    );
                    assert_eq!(
                        w0.jobs[job_idx].holder, None,
                        "vacated job {job_idx} still held by {id}"
                    );
                    retired_survivors += 1;
                }
            }
        }
        assert!(aged_59_survivors > 0, "expected surviving age 59->60 citizens");
        assert!(retired_survivors > 0, "expected surviving retired citizens");

        // `summarize_world` must reflect aged citizens in bucket 4 (60..=74), not stale bucket 3.
        let meta = city.two_tier.as_ref().unwrap().live_meta[&0];
        assert!(
            meta.age_buckets[4] >= (aged_59_survivors + retired_survivors) as u32,
            "summary buckets reverted to stale ages: {:?}",
            meta.age_buckets
        );
        assert!(city.conservation_invariants().is_exact());
    }
}

#[cfg(test)]
mod wave6_tests {
    use super::*;

    #[test]
    fn demotion_and_hydration_catchup_preserve_emigrants_without_fake_deaths() {
        let mut city = City::two_tier(101, 4_000, 150);
        city.cores = 1;
        let q0_centre = city.quarters[0].centre;
        let q1_centre = city.quarters[1].centre;
        city.watch(Some((q0_centre, 0.0)));
        let pop_before = city.people();
        let money_before = city.all_money();

        let moved_count = {
            let w0 = city.open(0).unwrap();
            let (a, b) = w0.couples()[0];
            w0.who_mut(b).home = w0.who(a).home;
            let count = 1 + u64::from(w0.with(a).is_some());
            w0.move_out(a, 1, Push::Up, 0);
            count
        };

        // Demote immediately without calling `advance()` so `w.leaving` must be
        // drained during demotion rather than dropped into the snapshot.
        city.watch(None);
        assert_eq!(city.moves, 1, "emigrant household dropped on demotion");
        assert_eq!(city.people(), pop_before);
        assert_eq!(city.all_money(), money_before);
        assert_eq!(
            queued_arrives_pop(&city.quarters[1].arrives),
            moved_count,
            "destination quarter missing queued movers after demotion"
        );
        let after_demote = city.conservation_invariants();
        assert!(after_demote.is_exact(), "demotion drift: {after_demote:?}");
        assert_eq!(after_demote.pop_err, 0);
        assert_eq!(after_demote.total_deaths, 0);

        // Advance the clock while q1 is Cohort, then hydrate q1 so catch-up runs
        // `w.advance(city_now - w.now)` and drains any emitted `w.leaving`.
        city.advance(HOUR);
        city.watch(Some((q1_centre, 0.0)));
        assert!(city.quarters[1].arrives.is_empty());
        assert!(city.open(1).unwrap().leaving.is_empty());
        let after_hydrate = city.conservation_invariants();
        assert!(after_hydrate.is_exact(), "hydrate drift: {after_hydrate:?}");
        assert_eq!(after_hydrate.pop_err, 0);
        // Any delta in living count during the 1-hour catch-up advance must be
        // accounted for by balanced birth/death/newcomer counters, never by a
        // dropped emigrant.
        assert!(after_hydrate.ledger_balanced);
    }

    #[test]
    fn non_two_tier_live_updates_near_quarter_report() {
        let mut city = City::new(17, 4, 30);
        city.cores = 1;
        let q0_centre = city.quarters[0].centre;
        city.watch(Some((q0_centre, 0.0)));

        let stale_people = city.quarters[0].report.people;
        let live_report = {
            let w0 = city.open(0).unwrap();
            let (a, b) = w0.couples()[0];
            w0.who_mut(b).home = w0.who(a).home;
            w0.move_out(a, 1, Push::Up, 0);
            w0.quarter_report()
        };
        assert_ne!(stale_people, live_report.people);

        let now = city.now;
        city.live(&[0], |_| now, false);
        assert_eq!(city.quarters[0].report.people, live_report.people);
        assert_eq!(city.quarters[0].report.posts, live_report.posts);
        assert_eq!(city.view[0].people, live_report.people);
        assert_eq!(city.view[0].posts, live_report.posts);
    }

    #[test]
    fn all_money_avoids_intermediate_i64_overflow() {
        let mut city = City::two_tier(9, 1_000, 150);
        assert!(city.quarters.len() >= 3);
        for (idx, q) in city.quarters.iter_mut().enumerate() {
            let State::Cohort(s) = &mut q.state else {
                unreachable!("fresh two_tier city must be Cohort");
            };
            s.total_money_cents = match idx {
                0 => i64::MAX,
                1 => 100,
                2 => -100,
                _ => 0,
            };
        }
        assert_eq!(city.all_money(), i64::MAX);
    }

    #[test]
    fn step_cohorts_day_single_vs_multi_core_parity() {
        let run = |cores: usize| {
            let mut city = City::two_tier(314, 25_000, 150);
            assert!(
                city.quarters.len() >= 64,
                "expected >= 64 Cohort quarters to exercise parallel slice path"
            );
            city.cores = cores;
            city.advance(5 * DAY);
            let chk = city.conservation_invariants();
            assert!(chk.is_exact(), "cores={cores} drift: {chk:?}");
            (city.state_hash(), chk, city.all_money(), city.people())
        };
        let (h1, c1, m1, p1) = run(1);
        let (h4, c4, m4, p4) = run(4);
        assert_eq!(h1, h4, "1-core vs 4-core state_hash mismatch");
        assert_eq!(m1, m4);
        assert_eq!(p1, p4);
        assert_eq!(c1.total_births, c4.total_births);
        assert_eq!(c1.total_deaths, c4.total_deaths);
        assert_eq!(c1.total_living, c4.total_living);
    }

    #[test]
    fn join_all_scoped_preserves_order_and_returns_worker_panic_after_joining_all() {
        let ok = std::thread::scope(|scope| {
            let handles = (0..4usize).map(|i| scope.spawn(move || i * 10 + 1)).collect();
            join_all_scoped(handles)
        })
        .expect("all workers succeed");
        assert_eq!(ok, vec![1, 11, 21, 31]);

        let finished = std::sync::atomic::AtomicBool::new(false);
        let err = std::thread::scope(|scope| {
            let f_ref = &finished;
            let handles = vec![
                scope.spawn(move || -> usize { panic!("cohort boom 42") }),
                scope.spawn(move || {
                    f_ref.store(true, Ordering::Release);
                    99usize
                }),
            ];
            join_all_scoped(handles)
        })
        .expect_err("panicking worker must return Err");
        assert!(
            finished.load(Ordering::Acquire),
            "sibling worker must be joined before returning Err"
        );
        let msg = err
            .downcast_ref::<&str>()
            .copied()
            .expect("original panic payload preserved");
        assert_eq!(msg, "cohort boom 42");
    }
}
