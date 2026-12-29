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
use crate::living::love::Kid;
use crate::living::makeup::MadeUp;
use crate::living::moving::Push;
use crate::living::plan::Cut;
use crate::living::rng::Rng;
use crate::living::story::What;
use crate::living::world::{AdvProfile, Purse, RouteTable, World};
use bevy_math::Vec2;
use std::cell::RefCell;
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

fn env_resident() -> bool {
    if cfg!(target_arch = "wasm32") {
        return false;
    }
    std::env::var_os("FP_ERIS_RESIDENT").is_some_and(|v| v == "1")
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
    pool: Option<WorkerPool>,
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
            pool: None,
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
                State::Open(_) | State::Resident(_) => 0,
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
        self.live(&batch, |_| now, false);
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
        let q = &mut self.quarters[quarter];
        match &mut q.state {
            State::Open(w) => {
                q.dirty_land = true;
                Some(w)
            }
            State::Resident(_) | State::Folded(_) => None,
        }
    }

    /// A copy of any quarter as it was when it last lived, to read in.
    pub fn read(&self, quarter: usize) -> World {
        match &self.quarters[quarter].state {
            State::Open(w) | State::Resident(w) => World::clone(w),
            State::Folded(b) => World::unfold(self.ground.land(quarter), b),
        }
    }

    /// Lives on for some seconds. Far quarters take turns: each lives a whole day at
    /// a time, once a day.
    pub fn advance(&mut self, seconds: Time) {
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

    /// Brings some quarters to a time, all at once, then lets people through.
    fn live(&mut self, batch: &[usize], until: impl Fn(usize) -> Time, profile: bool) -> CityProfile {
        let view = Arc::clone(&self.view);
        let (of, ground) = (self.quarters.len(), self.ground.clone());
        let rules = self.rules;
        static ENV_TURBO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static ENV_RUMOR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let self_turbo = self.turbo;
        let resident = self.resident;
        let env_turbo = !cfg!(target_arch = "wasm32")
            && *ENV_TURBO.get_or_init(|| {
                std::env::var_os("FP_ERIS_TURBO").is_some_and(|v| v == "1")
            });
        let env_rumor = !cfg!(target_arch = "wasm32")
            && *ENV_RUMOR.get_or_init(|| {
                std::env::var_os("FP_ERIS_RUMOR").is_some_and(|v| v == "1")
            });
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
            report: Report,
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
                report: q.report,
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
                };
                if self_turbo {
                    w.enable_turbo();
                } else if env_turbo {
                    w.enable_phase_wheel();
                }
                if env_rumor {
                    w.enable_rumor_ring();
                }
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
                let (report, state, dirty_land) = if job.is_near {
                    (job.report, State::Open(w), job.dirty_land)
                } else if resident {
                    w.watch(None);
                    let t_rep = profile.then(Instant::now);
                    let rep = w.quarter_report();
                    if let Some(t) = t_rep {
                        prof.report_ns += t.elapsed().as_nanos() as u64;
                    }
                    (rep, State::Resident(w), job.dirty_land)
                } else {
                    let t_rep = profile.then(Instant::now);
                    let rep = w.quarter_report();
                    if let Some(t) = t_rep {
                        prof.report_ns += t.elapsed().as_nanos() as u64;
                    }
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
                    (rep, State::Folded(folded), false)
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
        (0..self.quarters.len())
            .map(|i| self.read(i).all_money())
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inner::{Habit, Mark, Memory, Source, Word};
    use crate::living::circles::Secret;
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
}
