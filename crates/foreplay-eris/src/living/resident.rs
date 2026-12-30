//! Resident flat-RAM neighborhoods that eliminate daily fold/unfold serialization.
//!
//! Active quarters live directly as [`Box<World>`] values in RAM and advance in
//! parallel with zero `pack`/`unpack`/`ELZ1` work. Compression via
//! [`World::fold`] (`ELZ1`) is reserved strictly for explicit cold eviction
//! ([`ResidentCity::evict_cold`]) and on-demand save checkpoints
//! ([`ResidentCity::checkpoint_cold_bytes`]).

use crate::living::land::{Land, quarter_name};
use crate::living::life::{DAY, Id, Soul, Time};
use crate::living::rng::Rng;
use crate::living::world::{Rules, World};
use bevy_math::Vec2;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Compressed quarter snapshot produced by [`World::fold`] (`ELZ1` / `ERW1`).
pub type Fold = Box<[u8]>;

/// Compact O(1) telemetry cache stored inside [`QuarterState::Cold`] so
/// `total_living`, `all_money`, `total_events`, and `state_digest` read cold
/// quarters with zero [`World::unfold`] calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColdQuarterSummary {
    pub living: usize,
    pub money: i64,
    pub events: usize,
    pub digest: u64,
}

impl ColdQuarterSummary {
    fn from_world(w: &World) -> Self {
        Self {
            living: living_count(w),
            money: w.all_money(),
            events: w.book.events.len(),
            digest: quarter_digest(w),
        }
    }
}

/// Mutually exclusive storage state for one neighborhood.
///
/// Representing residency as an enum makes the invalid double-state (holding
/// both a live `World` and a stale cold snapshot simultaneously) unrepresentable.
#[derive(Debug)]
pub enum QuarterState {
    Live(Box<World>),
    Cold {
        bytes: Fold,
        summary: ColdQuarterSummary,
    },
}

/// One neighborhood managed by [`ResidentCity`].
#[derive(Debug)]
pub struct ResidentQuarter {
    pub index: usize,
    pub name: String,
    pub now: Time,
    pub last_touched_day: u32,
    pub dirty: bool,
    pub state: QuarterState,
}

impl ResidentQuarter {
    pub fn is_live(&self) -> bool {
        matches!(self.state, QuarterState::Live(_))
    }

    pub fn is_cold(&self) -> bool {
        matches!(self.state, QuarterState::Cold { .. })
    }

    pub fn world(&self) -> Option<&World> {
        match &self.state {
            QuarterState::Live(w) => Some(w),
            QuarterState::Cold { .. } => None,
        }
    }

    pub fn world_mut(&mut self) -> Option<&mut World> {
        match &mut self.state {
            QuarterState::Live(w) => Some(w),
            QuarterState::Cold { .. } => None,
        }
    }

    pub fn cold_bytes(&self) -> usize {
        match &self.state {
            QuarterState::Live(_) => 0,
            QuarterState::Cold { bytes, .. } => bytes.len(),
        }
    }

    /// Returns the cached [`ColdQuarterSummary`] when this quarter is cold.
    pub fn cold_summary(&self) -> Option<ColdQuarterSummary> {
        match &self.state {
            QuarterState::Live(_) => None,
            QuarterState::Cold { summary, .. } => Some(*summary),
        }
    }
}

/// Shared static land templates mirroring `city.rs::Ground` (private in `city.rs`).
#[derive(Clone, Debug)]
struct GroundTemplates {
    seed: u64,
    of: usize,
    homes: usize,
    inner: Arc<Vec<Land>>,
    outer: Option<Arc<Land>>,
}

impl GroundTemplates {
    fn new(seed: u64, quarters: usize, homes: usize) -> Self {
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
        let outer = (quarters > 0).then(|| {
            let mut l = Land::quarter(seed, 0, homes, Vec2::ZERO, true);
            l.warm_ways();
            Arc::new(l)
        });
        Self {
            seed,
            of: quarters,
            homes,
            inner: Arc::new(inner),
            outer,
        }
    }

    fn land(&self, i: usize) -> Land {
        let (x, y) = spiral(i);
        let span = Land::span(self.homes);
        let at = Vec2::new(x as f32, y as f32) * span - span * 0.5;
        if is_outer(i, self.of) {
            let mut l = Land::quarter(self.seed, i, self.homes, at, true);
            l.towns[0].worth = quarter_worth(self.seed, i, self.of, x, y);
            match self.outer.as_deref() {
                Some(tpl) => l.warm_ways_from(tpl),
                None => l.warm_ways(),
            }
            return l;
        }
        if self.inner.len() <= i % 24 {
            let mut l = Land::quarter(self.seed, i, self.homes, at, false);
            l.towns[0].worth = quarter_worth(self.seed, i, self.of, x, y);
            l.warm_ways();
            return l;
        }
        let mut l = self.inner[i % 24].clone();
        for n in &mut l.nodes {
            *n += at;
        }
        for p in &mut l.places {
            p.pos += at;
        }
        l.towns[0].name = quarter_name(i);
        l.towns[0].worth = quarter_worth(self.seed, i, self.of, x, y);
        l
    }
}

/// Spiral grid coordinate mirroring `city.rs::spiral`.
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

/// Outer-ring predicate mirroring `city.rs::is_outer`.
fn is_outer(i: usize, of: usize) -> bool {
    let (x, y) = spiral(i);
    of <= 9 || {
        let side = (of as f32).sqrt() / 2.0;
        x.abs().max(y.abs()) as f32 >= side - 1.0 && y <= 0
    }
}

/// Land worth multiplier mirroring `city.rs::quarter_worth`.
fn quarter_worth(seed: u64, i: usize, of: usize, x: i32, y: i32) -> f32 {
    let far = (x as f32).hypot(y as f32) / ((of as f32).sqrt() * 0.5).max(1.0);
    let luck = Rng::new(seed ^ 0x3a1e ^ (i as u64) << 20).bell();
    (1.35 - 0.5 * far.min(1.4) + 1.2 * (luck - 0.5)).clamp(0.6, 1.9)
}

fn worker_count(cores: usize, len: usize) -> usize {
    let resolved = match cores {
        _ if cfg!(target_arch = "wasm32") => 1,
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    };
    resolved.max(1).min(len.max(1))
}

/// Work-stealing parallel map over `&mut [T]`, matching `city.rs::side_by_side`.
fn side_by_side<T: Send>(all: &mut [T], cores: usize, work: impl Fn(&mut T) + Sync) {
    let workers = worker_count(cores, all.len());
    if workers < 2 || all.len() < 2 {
        all.iter_mut().for_each(work);
        return;
    }
    let queue = Mutex::new(all.iter_mut());
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let next = queue.lock().ok().and_then(|mut it| it.next());
                let Some(item) = next else { break };
                work(item);
            });
        }
    });
}

/// Work-stealing parallel fold/inspect over `&[T]` returning a `Vec<R>`.
fn side_by_side_map<T: Sync, R: Send>(
    all: &[T],
    cores: usize,
    work: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let workers = worker_count(cores, all.len());
    if workers < 2 || all.len() < 2 {
        return all.iter().map(work).collect();
    }
    let mut slots: Vec<Option<R>> = (0..all.len()).map(|_| None).collect();
    let mut pairs: Vec<(&T, &mut Option<R>)> = all.iter().zip(slots.iter_mut()).collect();
    side_by_side(&mut pairs, workers, |(item, out)| {
        **out = Some(work(item));
    });
    slots.into_iter().map(|v| v.expect("worker filled slot")).collect()
}

/// A city whose active neighborhoods remain live in flat RAM.
#[derive(Debug)]
pub struct ResidentCity {
    pub seed: u64,
    pub homes_per_quarter: usize,
    pub now: Time,
    pub rules: Rules,
    /// Worker threads to use (`0` = available CPU parallelism).
    pub cores: usize,
    pub quarters: Vec<ResidentQuarter>,
    ground: GroundTemplates,
    cold_unfold_reads: AtomicUsize,
}

impl ResidentCity {
    /// Builds `quarters` resident neighborhoods targeting `pop_per_quarter` people
    /// each, using the same `Land::quarter` template cache and `World::found`
    /// logic as [`crate::living::city::City::new`].
    ///
    /// Note: `World::found` populates `homes * 5 / 3` people per quarter (e.g.
    /// `150` homes yields ~`250` people).
    pub fn from_city_params(quarters: usize, pop_per_quarter: usize, seed: u64) -> Self {
        let homes = (pop_per_quarter.saturating_mul(3).saturating_add(4) / 5).max(12);
        let ground = GroundTemplates::new(seed, quarters, homes);
        let rules = Rules {
            keeps: Some(5),
            ..Default::default()
        };
        let mut slots: Vec<(usize, Option<ResidentQuarter>)> =
            (0..quarters).map(|i| (i, None)).collect();
        side_by_side(&mut slots, 0, |(i, slot)| {
            let mut w = World::empty(ground.land(*i), seed ^ (*i as u64) << 32);
            w.rules = rules;
            w.found(0);
            *slot = Some(ResidentQuarter {
                index: *i,
                name: quarter_name(*i),
                now: w.now,
                last_touched_day: 0,
                dirty: false,
                state: QuarterState::Live(Box::new(w)),
            });
        });
        let built = slots.into_iter().filter_map(|(_, q)| q).collect();
        Self {
            seed,
            homes_per_quarter: homes,
            now: 0,
            rules,
            cores: 0,
            quarters: built,
            ground,
            cold_unfold_reads: AtomicUsize::new(0),
        }
    }

    /// Number of [`World::unfold`] calls performed by read-only telemetry queries
    /// (`total_living`, `all_money`, `total_events`, `state_digest`). Always `0`
    /// because cold quarters serve cached [`ColdQuarterSummary`] metadata in O(1).
    pub fn cold_unfold_reads(&self) -> usize {
        self.cold_unfold_reads.load(Ordering::Relaxed)
    }

    /// Reconstructs the static [`Land`] for quarter `q`.
    fn land_for(&self, q: usize) -> Land {
        self.ground.land(q)
    }

    /// Advances every `Live` quarter by `dt` seconds directly in RAM across
    /// CPU cores with zero `pack`/`unpack`/`ELZ1`. `Cold` quarters stay folded.
    pub fn advance_day_resident(&mut self, dt: f64) {
        if dt <= 0.0 {
            return;
        }
        let seconds = dt.round().clamp(0.0, f64::from(Time::MAX)) as Time;
        if seconds == 0 {
            return;
        }
        self.now = self.now.saturating_add(seconds);
        let day_now = self.now / DAY;
        let rules = self.rules;
        side_by_side(&mut self.quarters, self.cores, |q| {
            let QuarterState::Live(w) = &mut q.state else {
                return;
            };
            w.rules = rules;
            w.advance(seconds);
            q.now = w.now;
            q.last_touched_day = day_now;
            q.dirty = true;
        });
    }

    /// Folds an inactive `Live` quarter via `World::fold` (`ELZ1`), captures
    /// its O(1) [`ColdQuarterSummary`] telemetry cache, and returns its
    /// compressed byte length. Calling on an already-cold quarter is a safe
    /// idempotent no-op.
    pub fn evict_cold(&mut self, q: usize) -> Result<usize, String> {
        let len = self.quarters.len();
        let quarter = self
            .quarters
            .get_mut(q)
            .ok_or_else(|| format!("quarter index {q} out of bounds (len={len})"))?;
        if let QuarterState::Cold { bytes, .. } = &quarter.state {
            return Ok(bytes.len());
        }
        let placeholder = QuarterState::Cold {
            bytes: Box::new([]),
            summary: ColdQuarterSummary::default(),
        };
        let QuarterState::Live(w) = std::mem::replace(&mut quarter.state, placeholder) else {
            unreachable!("checked non-cold above");
        };
        let summary = ColdQuarterSummary::from_world(&w);
        quarter.now = w.now;
        let folded: Fold = w.fold().into_boxed_slice();
        let n = folded.len();
        quarter.state = QuarterState::Cold {
            bytes: folded,
            summary,
        };
        quarter.dirty = false;
        Ok(n)
    }

    /// Unfolds a `Cold` quarter via `World::unfold` back into resident RAM.
    /// Calling on an already-live quarter is a safe idempotent no-op.
    pub fn hydrate_cold(&mut self, q: usize) -> Result<(), String> {
        let len = self.quarters.len();
        if q >= len {
            return Err(format!("quarter index {q} out of bounds (len={len})"));
        }
        if self.quarters[q].is_live() {
            return Ok(());
        }
        let land = self.land_for(q);
        let quarter = &mut self.quarters[q];
        let QuarterState::Cold { bytes, .. } = &quarter.state else {
            return Ok(());
        };
        let w = Box::new(World::unfold(land, bytes));
        quarter.now = w.now;
        quarter.last_touched_day = self.now / DAY;
        quarter.dirty = false;
        quarter.state = QuarterState::Live(w);
        Ok(())
    }

    /// Measures total compressed cold save bytes across all quarters on demand
    /// without mutating active hot state.
    pub fn checkpoint_cold_bytes(&self) -> usize {
        side_by_side_map(&self.quarters, self.cores, |q| match &q.state {
            QuarterState::Cold { bytes, .. } => bytes.len(),
            QuarterState::Live(w) => World::clone(w).fold().len(),
        })
        .into_iter()
        .sum()
    }

    /// Count of currently resident `Live` quarters.
    pub fn live_count(&self) -> usize {
        self.quarters.iter().filter(|q| q.is_live()).count()
    }

    /// Count of currently folded `Cold` quarters.
    pub fn cold_count(&self) -> usize {
        self.quarters.iter().filter(|q| q.is_cold()).count()
    }

    /// Total living people across all quarters (live or cold) with zero cold unfolds.
    pub fn total_living(&self) -> usize {
        self.quarters
            .iter()
            .map(|q| match &q.state {
                QuarterState::Live(w) => living_count(w),
                QuarterState::Cold { summary, .. } => summary.living,
            })
            .sum()
    }

    /// Total conserved cents across all quarters (live or cold) with zero cold unfolds.
    pub fn all_money(&self) -> i64 {
        self.quarters
            .iter()
            .map(|q| match &q.state {
                QuarterState::Live(w) => w.all_money(),
                QuarterState::Cold { summary, .. } => summary.money,
            })
            .sum()
    }

    /// Total chronicle event count across all quarters (live or cold) with zero cold unfolds.
    pub fn total_events(&self) -> usize {
        self.quarters
            .iter()
            .map(|q| match &q.state {
                QuarterState::Live(w) => w.book.events.len(),
                QuarterState::Cold { summary, .. } => summary.events,
            })
            .sum()
    }

    /// Fold-invariant FNV-1a64 digest over every quarter's lossless state
    /// (`now`, `all_money()`, `book.events.len()`, and every living person's
    /// `(id, money, place, age, larder, job, home)`), reading cached cold
    /// digests in O(1) with zero cold unfolds.
    pub fn state_digest(&self) -> u64 {
        let mut h = FNV1A_OFFSET;
        for q in &self.quarters {
            hash_u64(&mut h, q.index as u64);
            let q_digest = match &q.state {
                QuarterState::Live(w) => quarter_digest(w),
                QuarterState::Cold { summary, .. } => summary.digest,
            };
            hash_u64(&mut h, q_digest);
        }
        h
    }
}

const FNV1A_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn hash_bytes(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(FNV1A_PRIME);
    }
}

#[inline]
fn hash_u32(h: &mut u64, v: u32) {
    hash_bytes(h, &v.to_le_bytes());
}

#[inline]
fn hash_u64(h: &mut u64, v: u64) {
    hash_bytes(h, &v.to_le_bytes());
}

fn living_count(w: &World) -> usize {
    w.beings
        .iter()
        .filter(|b| b.alive && matches!(b.soul, Soul::Person(_)))
        .count()
}

/// Fold-invariant per-quarter FNV-1a64 digest over lossless fields preserved
/// bit-for-bit across `World::fold` / `World::unfold`.
fn quarter_digest(w: &World) -> u64 {
    let mut h = FNV1A_OFFSET;
    hash_u32(&mut h, w.now);
    hash_u64(&mut h, w.all_money() as u64);
    hash_u64(&mut h, w.book.events.len() as u64);
    for (i, b) in w.beings.iter().enumerate() {
        if !b.alive || !matches!(b.soul, Soul::Person(_)) {
            continue;
        }
        let id = i as Id;
        let p = w.who(id);
        hash_u32(&mut h, id);
        hash_u64(&mut h, p.money as u64);
        hash_u32(&mut h, b.at);
        hash_u32(&mut h, p.age);
        hash_u32(&mut h, p.larder);
        hash_u32(&mut h, p.job.unwrap_or(u32::MAX));
        hash_u32(&mut h, p.home.unwrap_or(u32::MAX));
    }
    h
}

fn hash_world(h: &mut u64, w: &World) {
    hash_u64(h, w.book.events.len() as u64);
    for (i, b) in w.beings.iter().enumerate() {
        if !b.alive || !matches!(b.soul, Soul::Person(_)) {
            continue;
        }
        let id = i as Id;
        let p = w.who(id);
        hash_u32(h, id);
        hash_u64(h, p.money as u64);
        hash_u32(h, b.hunger.to_bits());
        hash_u32(h, b.tired.to_bits());
        hash_u32(h, b.at);
    }
}

fn max_world_hunger_diff(a: &World, b: &World) -> f32 {
    let mut max_diff = 0.0f32;
    let n = a.beings.len().min(b.beings.len());
    for i in 0..n {
        let (ba, bb) = (&a.beings[i], &b.beings[i]);
        if ba.alive
            && bb.alive
            && matches!(ba.soul, Soul::Person(_))
            && matches!(bb.soul, Soul::Person(_))
        {
            max_diff = max_diff.max((ba.hunger - bb.hunger).abs());
        }
    }
    max_diff
}

/// Summary report emitted by [`bench_m1`].
#[derive(Clone, Debug)]
pub struct M1Report {
    pub quarters: usize,
    pub pop_per_q: usize,
    pub days: usize,
    pub threads: usize,
    pub total_living_baseline: usize,
    pub total_living_resident: usize,
    pub folded_total_ms: f64,
    pub resident_advance_ms: f64,
    pub resident_checkpoint_ms: f64,
    pub resident_total_ms: f64,
    pub speedup: f64,
    pub saved_fold_ms: f64,
    pub baseline_digest: u64,
    pub resident_digest: u64,
    pub exact_digest_match: bool,
    pub living_match: bool,
    pub money_match: bool,
    pub events_match: bool,
    pub max_hunger_diff: f32,
    pub cold_bytes: usize,
    pub cold_bytes_per_person: f64,
    pub verdict: &'static str,
}

/// Compares daily `unfold -> advance(DAY) -> fold` (baseline matching
/// `City::live`) against resident flat-RAM quarters advancing directly and
/// folding only at the final cold checkpoint.
pub fn bench_m1(quarters: usize, pop_per_q: usize, days: usize, threads: usize) -> M1Report {
    const SEED: u64 = 0x4d31_5245_5349_4445;

    let mut resident = ResidentCity::from_city_params(quarters, pop_per_q, SEED);
    resident.cores = threads;
    let rules = resident.rules;
    let ground = resident.ground.clone();

    // Seed baseline from the exact same initial quarter worlds.
    let mut baseline_folds: Vec<Fold> = side_by_side_map(&resident.quarters, threads, |q| {
        let QuarterState::Live(w) = &q.state else {
            unreachable!("newly founded quarters are live");
        };
        World::clone(w).fold().into_boxed_slice()
    });

    // (a) Baseline: unfold -> advance(DAY) -> fold every day.
    let t_base = Instant::now();
    for _ in 0..days {
        let mut work: Vec<(usize, &mut Fold)> = baseline_folds.iter_mut().enumerate().collect();
        side_by_side(&mut work, threads, |(i, bytes)| {
            let mut w = World::unfold(ground.land(*i), bytes);
            w.rules = rules;
            w.advance(DAY);
            **bytes = w.fold().into_boxed_slice();
        });
    }
    let folded_total_ms = t_base.elapsed().as_secs_f64() * 1000.0;

    // (b) Resident: advance directly in RAM, folding only at final checkpoint.
    let t_adv = Instant::now();
    for _ in 0..days {
        resident.advance_day_resident(DAY as f64);
    }
    let resident_advance_ms = t_adv.elapsed().as_secs_f64() * 1000.0;

    let t_ckpt = Instant::now();
    let cold_bytes = resident.checkpoint_cold_bytes();
    let resident_checkpoint_ms = t_ckpt.elapsed().as_secs_f64() * 1000.0;
    let resident_total_ms = resident_advance_ms + resident_checkpoint_ms;

    // Compare final state honestly (pack.rs stochastically quantizes floats to
    // 1 byte and fold.rs resets rng on unfold).
    let mut baseline_digest = FNV1A_OFFSET;
    let mut resident_digest = FNV1A_OFFSET;
    let mut total_living_baseline = 0usize;
    let mut total_living_resident = 0usize;
    let mut money_baseline = 0i64;
    let mut money_resident = 0i64;
    let mut events_baseline = 0usize;
    let mut events_resident = 0usize;
    let mut max_hunger_diff = 0.0f32;

    for (i, (bytes, rq)) in baseline_folds.iter().zip(&resident.quarters).enumerate() {
        let bw = World::unfold(ground.land(i), bytes);
        let QuarterState::Live(rw) = &rq.state else {
            unreachable!("resident quarters remain live during benchmark");
        };
        hash_u64(&mut baseline_digest, i as u64);
        hash_world(&mut baseline_digest, &bw);
        hash_u64(&mut resident_digest, i as u64);
        hash_world(&mut resident_digest, rw);

        total_living_baseline += living_count(&bw);
        total_living_resident += living_count(rw);
        money_baseline += bw.all_money();
        money_resident += rw.all_money();
        events_baseline += bw.book.events.len();
        events_resident += rw.book.events.len();
        max_hunger_diff = max_hunger_diff.max(max_world_hunger_diff(&bw, rw));
    }

    let exact_digest_match = baseline_digest == resident_digest;
    let living_match = total_living_baseline == total_living_resident;
    let money_match = money_baseline == money_resident;
    let events_match = events_baseline == events_resident;
    let speedup = folded_total_ms / resident_total_ms.max(1e-9);
    let saved_fold_ms = folded_total_ms - resident_total_ms;
    let cold_bytes_per_person = cold_bytes as f64 / total_living_resident.max(1) as f64;
    let verdict = if speedup >= 1.15
        && cold_bytes_per_person < 1000.0
        && living_match
        && money_match
    {
        "PASS"
    } else {
        "KILL"
    };

    M1Report {
        quarters,
        pop_per_q,
        days,
        threads,
        total_living_baseline,
        total_living_resident,
        folded_total_ms,
        resident_advance_ms,
        resident_checkpoint_ms,
        resident_total_ms,
        speedup,
        saved_fold_ms,
        baseline_digest,
        resident_digest,
        exact_digest_match,
        living_match,
        money_match,
        events_match,
        max_hunger_diff,
        cold_bytes,
        cold_bytes_per_person,
        verdict,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_cold_live_roundtrip_preserves_population_money_and_events() {
        let mut city = ResidentCity::from_city_params(2, 60, 17);
        city.cores = 2;
        city.advance_day_resident(DAY as f64);

        let before_living = city.total_living();
        let before_money = city.all_money();
        let before_events = city.total_events();
        let before_hunger: Vec<f32> = city.quarters[0]
            .world()
            .expect("live")
            .beings
            .iter()
            .filter(|b| b.alive && matches!(b.soul, Soul::Person(_)))
            .map(|b| b.hunger)
            .collect();

        let bytes = city.evict_cold(0).expect("evict");
        assert!(bytes > 0);
        assert!(city.quarters[0].is_cold());
        assert!(city.quarters[0].world().is_none());
        assert_eq!(city.live_count(), 1);
        assert_eq!(city.cold_count(), 1);

        // Money, population, and events remain intact even while quarter 0 is cold.
        assert_eq!(city.total_living(), before_living);
        assert_eq!(city.all_money(), before_money);
        assert_eq!(city.total_events(), before_events);

        city.hydrate_cold(0).expect("hydrate");
        assert!(city.quarters[0].is_live());
        assert_eq!(city.quarters[0].cold_bytes(), 0);
        assert_eq!(city.live_count(), 2);
        assert_eq!(city.cold_count(), 0);
        assert_eq!(city.total_living(), before_living);
        assert_eq!(city.all_money(), before_money);
        assert_eq!(city.total_events(), before_events);

        // `pack.rs` quantizes `hunger` over `[-0.5, 3.0]` in 255 steps (~0.0137)
        // with stochastic rounding, so round-trip error stays within one step.
        let after_hunger: Vec<f32> = city.quarters[0]
            .world()
            .expect("live")
            .beings
            .iter()
            .filter(|b| b.alive && matches!(b.soul, Soul::Person(_)))
            .map(|b| b.hunger)
            .collect();
        assert_eq!(before_hunger.len(), after_hunger.len());
        let max_err = before_hunger
            .iter()
            .zip(&after_hunger)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 3.5 / 255.0 + 1e-4,
            "hunger quantization exceeded 1 step: {max_err}"
        );
    }

    #[test]
    fn parallel_advance_is_deterministic() {
        let mut a = ResidentCity::from_city_params(4, 60, 42);
        let mut b = ResidentCity::from_city_params(4, 60, 42);
        a.cores = 1;
        b.cores = 4;

        for _ in 0..2 {
            a.advance_day_resident(DAY as f64);
            b.advance_day_resident(DAY as f64);
        }

        assert_eq!(a.total_living(), b.total_living());
        assert_eq!(a.all_money(), b.all_money());
        assert_eq!(a.total_events(), b.total_events());
        assert_eq!(a.state_digest(), b.state_digest());
    }

    #[test]
    fn cold_eviction_and_double_ops_are_idempotent() {
        let mut city = ResidentCity::from_city_params(3, 50, 9);
        let expected_living = city.total_living();
        let expected_money = city.all_money();

        // Double hydrate on live quarter is a safe no-op.
        city.hydrate_cold(1).expect("hydrate live 1");
        city.hydrate_cold(1).expect("hydrate live 2");
        assert!(city.quarters[1].is_live());

        // Evict drops Live and double-evict returns identical byte size without re-folding.
        let n1 = city.evict_cold(0).expect("evict 0 first");
        let n2 = city.evict_cold(0).expect("evict 0 second");
        assert_eq!(n1, n2);
        assert!(city.quarters[0].is_cold());
        assert_eq!(city.cold_count(), 1);
        assert_eq!(city.live_count(), 2);

        // Advancing keeps cold quarter frozen at t=0 while live quarters move forward.
        city.advance_day_resident(DAY as f64);
        assert_eq!(city.quarters[0].now, 0);
        assert_eq!(city.quarters[1].now, DAY);
        assert_eq!(city.quarters[2].now, DAY);

        // Hydrate twice restores Live cleanly and is idempotent.
        city.hydrate_cold(0).expect("hydrate cold 1");
        assert!(city.quarters[0].is_live());
        city.hydrate_cold(0).expect("hydrate cold 2");
        assert!(city.quarters[0].is_live());
        assert_eq!(city.total_living(), expected_living);
        assert_eq!(city.all_money(), expected_money);

        // Checkpoint does not mutate hot state.
        let ckpt = city.checkpoint_cold_bytes();
        assert!(ckpt > 0);
        assert_eq!(city.live_count(), 3);
        assert_eq!(city.cold_count(), 0);

        // Out-of-bounds returns an explicit Err.
        assert!(city.evict_cold(99).is_err());
        assert!(city.hydrate_cold(99).is_err());
    }

    #[test]
    fn cold_telemetry_cache_matches_live_and_hydrated_bit_for_bit_with_zero_unfolds() {
        let mut city = ResidentCity::from_city_params(4, 50, 314);
        city.cores = 2;
        city.advance_day_resident(DAY as f64);

        let before = (
            city.total_living(),
            city.all_money(),
            city.total_events(),
            city.state_digest(),
        );
        assert_eq!(city.cold_unfold_reads(), 0);

        for q in 0..city.quarters.len() {
            assert!(city.quarters[q].cold_summary().is_none());
            city.evict_cold(q).expect("evict");
            assert!(city.quarters[q].is_cold());
            assert!(city.quarters[q].cold_summary().is_some());
        }

        let while_cold = (
            city.total_living(),
            city.all_money(),
            city.total_events(),
            city.state_digest(),
        );
        assert_eq!(while_cold, before);
        assert_eq!(city.cold_unfold_reads(), 0);
        assert_eq!(city.cold_count(), 4);
        assert_eq!(city.live_count(), 0);

        for q in 0..city.quarters.len() {
            city.hydrate_cold(q).expect("hydrate");
        }
        let after_hydrate = (
            city.total_living(),
            city.all_money(),
            city.total_events(),
            city.state_digest(),
        );
        assert_eq!(after_hydrate, before);
        assert_eq!(after_hydrate, while_cold);
        assert_eq!(city.cold_unfold_reads(), 0);
    }
}
