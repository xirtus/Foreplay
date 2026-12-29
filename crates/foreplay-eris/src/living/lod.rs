//! Two-tier causal LOD and lazy materialization for million-scale cities.
//!
//! Tier 0 holds live [`World`] instances for the quarters near the player (full
//! individuals, brains, stories, and events). Tier 1 folds every unvisited
//! quarter into a fixed 112-byte [`CohortQuarterSummary`] plus an append-only
//! [`CausalDelta`] log of 16-byte integer records. Population and money are
//! conserved with exact `i64`/`u64` arithmetic across background stepping,
//! inter-quarter migration, and `visit_quarter -> step -> unvisit_quarter`
//! round-trips.

use crate::living::land::{Land, PlaceKind};
use crate::living::life::{DAY, HOUR};
use crate::living::story::What;
use crate::living::world::{Purse, Rules, World};
use bevy_math::Vec2;
use std::time::Instant;

/// Sentinel indicating an empty delta chain for a quarter.
pub const NO_DELTA: u32 = u32::MAX;

/// Macroscopic event kinds recorded in [`CausalDelta`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DeltaKind {
    Births = 0,
    Deaths = 1,
    Crimes = 2,
    Marriages = 3,
    MigrationOut = 4,
    MigrationIn = 5,
    WageShift = 6,
    FoodHarvest = 7,
}

impl DeltaKind {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v & 0x07 {
            0 => Self::Births,
            1 => Self::Deaths,
            2 => Self::Crimes,
            3 => Self::Marriages,
            4 => Self::MigrationOut,
            5 => Self::MigrationIn,
            6 => Self::WageShift,
            _ => Self::FoodHarvest,
        }
    }
}

/// Compact 16-byte seed-reproducible delta record.
///
/// Packs exact `money_delta: i64` (8 B), exact `pop_delta: i32` (4 B), and
/// `(kind: u4 << 28) | (day: u28)` (4 B) into exactly 16 bytes with zero padding.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CausalDelta {
    money_delta: i64,
    pop_delta: i32,
    day_and_kind: u32,
}

const DAY_MASK: u32 = 0x0FFF_FFFF;

impl CausalDelta {
    #[inline]
    pub const fn new(day: u32, kind: DeltaKind, pop_delta: i32, money_delta: i64) -> Self {
        let day_and_kind = (day & DAY_MASK) | ((kind as u32) << 28);
        Self {
            money_delta,
            pop_delta,
            day_and_kind,
        }
    }

    #[inline]
    pub const fn day(self) -> u32 {
        self.day_and_kind & DAY_MASK
    }

    #[inline]
    pub const fn kind(self) -> DeltaKind {
        DeltaKind::from_u8((self.day_and_kind >> 28) as u8)
    }

    #[inline]
    pub const fn pop_delta(self) -> i32 {
        self.pop_delta
    }

    #[inline]
    pub const fn money_delta(self) -> i64 {
        self.money_delta
    }
}

/// Ultra-compact fixed-size summary for one background (Tier 1) quarter.
///
/// All population and money counters are exact integers so stepping millions of
/// people introduces zero floating-point drift.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CohortQuarterSummary {
    pub living: u64,
    pub total_money_cents: i64,
    pub employed: u64,
    pub births_total: u64,
    pub deaths_total: u64,
    pub crimes_total: u64,
    pub marriages_total: u64,
    pub food_units: i64,
    pub seed: u64,
    /// Age distribution buckets: `0..=17`, `18..=29`, `30..=44`, `45..=59`, `60..=74`, `75+`.
    pub age_buckets: [u32; 6],
    pub wealth_gini_x1000: u32,
    pub day_stamp: u32,
    /// Index of the most recent [`CausalDelta`] for this quarter, or [`NO_DELTA`].
    pub delta_log_head: u32,
    pub mood_x1000: i16,
    pub rough_x1000: u16,
}

impl Default for CohortQuarterSummary {
    fn default() -> Self {
        Self {
            living: 0,
            total_money_cents: 0,
            employed: 0,
            births_total: 0,
            deaths_total: 0,
            crimes_total: 0,
            marriages_total: 0,
            food_units: 0,
            seed: 0,
            age_buckets: [0; 6],
            wealth_gini_x1000: 350,
            day_stamp: 0,
            delta_log_head: NO_DELTA,
            mood_x1000: 0,
            rough_x1000: 200,
        }
    }
}

const _: () = assert!(core::mem::size_of::<CohortQuarterSummary>() <= 128);
const _: () = assert!(core::mem::size_of::<CohortQuarterSummary>() == 112);
const _: () = assert!(core::mem::size_of::<CausalDelta>() == 16);

/// Ledger record for an inter-quarter migration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MigrationRecord {
    pub day: u32,
    pub from: u32,
    pub to: u32,
    pub count: u64,
    pub money_cents: i64,
}

/// Summary metrics returned by [`TwoTierCity::step_day_coupled`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoupledDayStats {
    pub food_traded_units: u64,
    pub migrants_moved: u32,
    pub trade_value_cents: i64,
}

/// Exact integer conservation audit across Tier 0 + Tier 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConservationCheck {
    pub total_living: u64,
    pub expected_living: u64,
    pub pop_err: i64,
    pub total_money_cents: i64,
    pub expected_money_cents: i64,
    pub money_err_cents: i64,
    pub total_births: u64,
    pub total_newcomers: u64,
    pub total_deaths: u64,
    pub ledger_balanced: bool,
}

impl ConservationCheck {
    #[inline]
    pub const fn is_exact(&self) -> bool {
        self.pop_err == 0 && self.money_err_cents == 0 && self.ledger_balanced
    }
}

/// Pending event produced inside a parallel Tier-1 step before deterministic merge.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PendingDelta {
    pub(crate) quarter: u32,
    pub(crate) delta: CausalDelta,
}

/// Per-city benchmark metrics for [`bench_m4`].
#[derive(Clone, Debug)]
pub struct M4ScaleMetrics {
    pub target_people: u64,
    pub total_living_after: u64,
    pub total_quarters: usize,
    pub tier0_quarters: usize,
    pub tier1_quarters: usize,
    pub days_stepped: u32,
    pub ms_per_day: f64,
    pub bg_ms_per_day: f64,
    pub tier0_ms_per_day: f64,
    pub total_ram_bytes: usize,
    pub bytes_per_person: f64,
    pub delta_log_entries: usize,
    pub pop_conservation_err: i64,
    pub money_conservation_err_cents: i64,
    pub ledger_balanced: bool,
    pub determinism_match: bool,
    pub pass: bool,
}

/// Combined report returned by [`bench_m4`].
#[derive(Clone, Debug)]
pub struct M4Report {
    pub summary_bytes: usize,
    pub delta_bytes: usize,
    pub threads: usize,
    pub scale_1_2m: M4ScaleMetrics,
    pub scale_10m: M4ScaleMetrics,
    pub hydrate_visit_ms: f64,
    pub roundtrip_unvisit_ms: f64,
    pub money_conservation_err_cents: i64,
    pub pop_conservation_err: i64,
    pub determinism_match: bool,
    pub verdict: &'static str,
}

#[derive(Debug)]
pub(crate) struct QuarterSnapshot {
    pub(crate) bytes: Box<[u8]>,
    pub(crate) delta_head: u32,
}

/// Two-tier city pairing live Tier-0 [`World`] quarters with compact Tier-1 cohorts.
#[derive(Debug)]
pub struct TwoTierCity {
    seed: u64,
    day: u32,
    template_land: Land,
    summaries: Vec<CohortQuarterSummary>,
    live: Vec<Option<Box<World>>>,
    /// Lossless folded `World` snapshots for visited quarters (plus the delta cursor
    /// already represented by the snapshot), keeping `CohortQuarterSummary` compact (112 B)
    /// and cold 10M runs zero-overhead.
    snapshots: std::collections::BTreeMap<usize, QuarterSnapshot>,
    delta_log: Vec<CausalDelta>,
    delta_prev: Vec<u32>,
    migrations: Vec<MigrationRecord>,
    worker_scratch: Vec<Vec<PendingDelta>>,
    worker_totals: Vec<(u64, u64)>,
    initial_pop: u64,
    expected_pop: u64,
    expected_money_cents: i64,
    total_births: u64,
    total_deaths: u64,
}

#[inline]
pub(crate) fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn quarter_day_hash(seed: u64, quarter: usize, day: u32) -> u64 {
    let k = seed
        ^ (quarter as u64).wrapping_mul(0x517c_c1b7_2722_0a95)
        ^ u64::from(day).wrapping_mul(0x94d0_49bb_1331_11eb);
    mix64(k)
}

#[inline]
fn effective_threads(threads: usize) -> usize {
    match threads {
        _ if cfg!(target_arch = "wasm32") => 1,
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    }
}

/// Deterministic integer Poisson-like count for a cohort of size `living` with
/// daily per-capita rate `per_100k_day / 100_000`.
#[inline]
fn poisson_count(living: u64, per_100k_day: u64, h: u64) -> u64 {
    if living == 0 || per_100k_day == 0 {
        return 0;
    }
    let num = living.saturating_mul(per_100k_day);
    let base = num / 100_000;
    let rem = num % 100_000;
    let extra = u64::from((h % 100_000) < rem);
    base.saturating_add(extra)
}

#[inline]
fn age_bucket_for(age: u32) -> usize {
    match age {
        0..=17 => 0,
        18..=29 => 1,
        30..=44 => 2,
        45..=59 => 3,
        60..=74 => 4,
        _ => 5,
    }
}

#[inline]
fn age_buckets_for_living(living: u64) -> [u32; 6] {
    // Approximate urban age pyramid (sums strictly to `living` up to u32::MAX).
    let weights: [u64; 6] = [18, 20, 24, 20, 12, 6];
    let mut out = [0u32; 6];
    let mut assigned = 0u64;
    for i in 0..5 {
        let share = living.saturating_mul(weights[i]) / 100;
        let clamped = share.min(u64::from(u32::MAX));
        out[i] = clamped as u32;
        assigned = assigned.saturating_add(clamped);
    }
    let tail = living.saturating_sub(assigned).min(u64::from(u32::MAX));
    out[5] = tail as u32;
    out
}

#[inline]
pub(crate) fn age_buckets_add(buckets: &mut [u32; 6], idx: usize, count: u64) {
    buckets[idx] = u64::from(buckets[idx])
        .saturating_add(count)
        .min(u64::from(u32::MAX)) as u32;
}

#[inline]
pub(crate) fn age_buckets_sub(buckets: &mut [u32; 6], order: [usize; 6], mut count: u64) {
    for idx in order {
        if count == 0 {
            break;
        }
        let avail = u64::from(buckets[idx]);
        let take = avail.min(count);
        buckets[idx] = (avail - take) as u32;
        count -= take;
    }
}

#[inline]
fn age_buckets_step_year(buckets: &mut [u32; 6]) {
    let m0 = buckets[0] / 18;
    let m1 = buckets[1] / 12;
    let m2 = buckets[2] / 15;
    let m3 = buckets[3] / 15;
    let m4 = buckets[4] / 15;
    buckets[0] -= m0;
    buckets[1] = buckets[1].saturating_add(m0).saturating_sub(m1);
    buckets[2] = buckets[2].saturating_add(m1).saturating_sub(m2);
    buckets[3] = buckets[3].saturating_add(m2).saturating_sub(m3);
    buckets[4] = buckets[4].saturating_add(m3).saturating_sub(m4);
    buckets[5] = buckets[5].saturating_add(m4);
}

#[inline]
pub(crate) fn working_age(buckets: &[u32; 6]) -> u64 {
    u64::from(buckets[1]) + u64::from(buckets[2]) + u64::from(buckets[3]) + u64::from(buckets[4])
}

fn compute_gini_x1000(mut balances: Vec<i64>) -> u32 {
    let n = balances.len();
    if n == 0 {
        return 0;
    }
    let mut total = 0i128;
    for b in &mut balances {
        if *b < 0 {
            *b = 0;
        }
        total += i128::from(*b);
    }
    if total == 0 {
        return 0;
    }
    balances.sort_unstable();
    let n_i = n as i128;
    let mut weighted = 0i128;
    for (i, &x) in balances.iter().enumerate() {
        weighted += (2 * i as i128 - n_i + 1) * i128::from(x);
    }
    let num = weighted.max(0) * 1000;
    let den = n_i * total;
    (num / den).clamp(0, 1000) as u32
}

fn build_template_land(seed: u64, homes: usize) -> Land {
    let mut land = Land::quarter(seed, 0, homes.max(12), Vec2::ZERO, false);
    land.warm_ways();
    land
}

fn homes_for_quarter(people_per_quarter: usize) -> usize {
    // Land::quarter adds ~15 house flats on top of `homes`, and World::found
    // spawns `total_homes * 5 / 3` people.
    let target_homes = people_per_quarter.saturating_mul(3) / 5;
    target_homes.saturating_sub(12).max(24)
}

pub(crate) fn summarize_world(
    w: &World,
    prev: Option<&CohortQuarterSummary>,
    seed: u64,
) -> CohortQuarterSummary {
    let now_f = f64::from(w.now);
    let mut living = 0u64;
    let mut employed = 0u64;
    let mut age_buckets = [0u32; 6];
    let mut balances = Vec::with_capacity(w.people.len());
    let mut mood_sum = 0.0f64;

    for &id in &w.people {
        if !w.beings[id as usize].alive || !w.is_person(id) {
            continue;
        }
        let p = w.who(id);
        living += 1;
        if p.job.is_some() {
            employed += 1;
        }
        let b = age_bucket_for(p.age);
        age_buckets[b] = age_buckets[b].saturating_add(1);
        balances.push(p.money);
        mood_sum += f64::from(p.memories.mood(now_f));
    }

    let food_units = w.markets.first().map_or(0, |m| m.food.max(0.0) as i64);
    let mood_x1000 = if living > 0 {
        ((mood_sum / living as f64) * 1000.0)
            .round()
            .clamp(-1000.0, 1000.0) as i16
    } else {
        0
    };
    let rough_x1000 = (w.rough_town(0).clamp(0.0, 1.0) * 1000.0).round() as u16;
    let wealth_gini_x1000 = compute_gini_x1000(balances);

    let (births_total, deaths_total, crimes_total, marriages_total, delta_log_head) = match prev {
        Some(p) => (
            p.births_total,
            p.deaths_total,
            p.crimes_total,
            p.marriages_total,
            p.delta_log_head,
        ),
        None => (0, 0, 0, 0, NO_DELTA),
    };

    CohortQuarterSummary {
        living,
        total_money_cents: w.all_money(),
        employed,
        births_total,
        deaths_total,
        crimes_total,
        marriages_total,
        food_units,
        seed,
        age_buckets,
        wealth_gini_x1000,
        day_stamp: w.now / DAY,
        delta_log_head,
        mood_x1000,
        rough_x1000,
    }
}

fn spawn_world(land: Land, seed: u64, day_stamp: u32) -> World {
    let mut w = World::empty(land, seed);
    w.rules = Rules {
        keeps: Some(5),
        ..Default::default()
    };
    w.now = day_stamp.saturating_mul(DAY);
    w.next_hour = w.now.saturating_add(HOUR);
    w.found(0);
    w
}

pub(crate) fn set_world_total_money(w: &mut World, target_cents: i64) {
    let cur = i128::from(w.all_money());
    let diff = i128::from(target_cents) - cur;
    if let Some(next_out) = i128::from(w.outside).checked_add(diff)
        && let Ok(v) = i64::try_from(next_out)
    {
        w.outside = v;
        return;
    }
    let mut rem = diff;
    for tc in &mut w.town_cash {
        let next = (i128::from(*tc) + rem).clamp(i128::from(i64::MIN / 4), i128::from(i64::MAX / 4));
        rem -= next - i128::from(*tc);
        *tc = next as i64;
        if rem == 0 {
            return;
        }
    }
    w.outside = (i128::from(w.outside) + rem).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
}

fn remove_one_person(w: &mut World) -> Option<i64> {
    let id = w.people.pop()?;
    let money = w.who(id).money;
    w.pay(Purse::Person(id), Purse::Outside, money);
    if let Some(j) = w.who_mut(id).job.take() {
        w.jobs[j as usize].holder = None;
    }
    for f in &mut w.firms {
        if f.boss == Some(id) {
            f.boss = None;
        }
    }
    if let Some(partner) = w.partner(id) {
        let pp = w.who_mut(partner);
        pp.heart.partner = None;
        pp.heart.date = None;
    }
    for fp in &mut w.folk {
        if fp.heart.partner == Some(id) {
            fp.heart.partner = None;
        }
        if fp.heart.date.is_some_and(|d| d.with == id) {
            fp.heart.date = None;
        }
    }
    for k in &mut w.kids {
        if k.with == Some(id) {
            k.with = None;
        }
    }
    w.lurking.retain(|&o| o != id);
    let town = w.beings[id as usize].town;
    w.pass_on_pets(id, None);
    w.pass_on(id, None, town);
    let at = w.beings[id as usize].at;
    if let Some(trip) = w.beings[id as usize].trip.take() {
        if trip.mode == crate::living::life::Mode::Drive {
            w.off_the_road(id);
        }
        w.recycle_leg_buf(trip.legs);
        w.recycle_why_buf(trip.plan.why);
        w.travelling.retain(|&o| o != id);
    } else {
        w.land.places[at as usize].here.retain(|&o| o != id);
    }
    // Defensive cleanup in case `id` was still registered in town drivers.
    w.driving[town as usize].retain(|&o| o != id);
    let p = w.who_mut(id);
    p.home = None;
    p.car = None;
    p.heart.partner = None;
    p.heart.date = None;
    let b = &mut w.beings[id as usize];
    b.alive = false;
    b.stamp = b.stamp.wrapping_add(1);
    Some(money)
}

/// Removes up to `count` people from the tail of `w.people` in a single `O(N)`
/// pass across world tables instead of `O(k * N)` repeated calls to
/// `remove_one_person`, preserving exact money conservation and clearing all
/// back-references.
fn remove_people_bulk(w: &mut World, count: usize) {
    let k = count.min(w.people.len());
    if k == 0 {
        return;
    }
    if k == 1 {
        let _ = remove_one_person(w);
        return;
    }

    let start = w.people.len() - k;
    let removed_ids: Vec<crate::living::life::Id> = w.people.drain(start..).collect();
    let n_beings = w.beings.len();
    let mut is_removed = vec![false; n_beings];
    for &id in &removed_ids {
        is_removed[id as usize] = true;
    }
    let is_rm = |id: crate::living::life::Id| (id as usize) < n_beings && is_removed[id as usize];

    // 1. Per-removed-person O(1) updates: move pocket money to Outside, vacate
    //    jobs, break direct partner links, recycle active trips, mark dead.
    for &id in &removed_ids {
        let money = w.who(id).money;
        w.pay(Purse::Person(id), Purse::Outside, money);
        if let Some(j) = w.who_mut(id).job.take() {
            w.jobs[j as usize].holder = None;
        }
        if let Some(partner) = w.partner(id) {
            let pp = w.who_mut(partner);
            pp.heart.partner = None;
            pp.heart.date = None;
        }
        if let Some(trip) = w.beings[id as usize].trip.take() {
            w.recycle_leg_buf(trip.legs);
            w.recycle_why_buf(trip.plan.why);
        }
        let p = w.who_mut(id);
        p.home = None;
        p.car = None;
        p.heart.partner = None;
        p.heart.date = None;
        let b = &mut w.beings[id as usize];
        b.alive = false;
        b.stamp = b.stamp.wrapping_add(1);
    }

    // 2. Single O(|firms|) pass.
    for f in &mut w.firms {
        if f.boss.is_some_and(&is_rm) {
            f.boss = None;
        }
    }

    // 3. Single O(|folk|) pass.
    for fp in &mut w.folk {
        if fp.heart.partner.is_some_and(&is_rm) {
            fp.heart.partner = None;
            fp.heart.date = None;
        } else if fp.heart.date.is_some_and(|d| is_rm(d.with)) {
            fp.heart.date = None;
        }
    }

    // 4. Single O(|kids|) pass.
    for kid in &mut w.kids {
        if kid.with.is_some_and(&is_rm) {
            kid.with = None;
        }
    }

    // 5. Single O(|lurking|) pass.
    if !w.lurking.is_empty() {
        w.lurking.retain(|&o| !is_rm(o));
    }

    // 6. Single O(|beings|) pass for pets owned by removed persons.
    let mut pet_reassignments: Vec<(usize, Option<crate::living::life::Id>)> = Vec::new();
    for (idx, b) in w.beings.iter().enumerate() {
        if b.alive
            && let Some(owner) = b.owner
            && is_rm(owner)
        {
            let friend = w
                .who(owner)
                .ties
                .iter()
                .filter(|t| t.friends && w.beings[t.who as usize].alive)
                .max_by(|a, b| a.like.total_cmp(&b.like))
                .map(|t| t.who);
            pet_reassignments.push((idx, friend));
        }
    }
    for (pet_idx, new_owner) in pet_reassignments {
        w.beings[pet_idx].owner = new_owner;
    }

    // 7. Single O(|estates|) pass (mirroring `World::pass_on(id, None, town)`).
    for e in w.estates.iter_mut().flatten() {
        if let crate::living::estate::Owner::Person(owner) = e.owner
            && is_rm(owner)
        {
            let town = w.beings[owner as usize].town;
            e.owner = crate::living::estate::Owner::Town(town);
            e.loan = 0;
        }
    }

    // 8. Single linear passes over travelling, street cars, town drivers, and places.
    if !w.travelling.is_empty() {
        w.travelling.retain(|&o| !is_rm(o));
    }
    if !w.street.cars.is_empty() {
        w.street.cars.retain(|c| !is_rm(c.id));
    }
    for drivers in &mut w.driving {
        if !drivers.is_empty() {
            drivers.retain(|&o| !is_rm(o));
        }
    }
    for place in &mut w.land.places {
        if !place.here.is_empty() {
            place.here.retain(|&o| !is_rm(o));
        }
    }
}

pub(crate) fn set_world_living(w: &mut World, target_living: usize) {
    if w.people.len() > target_living {
        remove_people_bulk(w, w.people.len() - target_living);
    }
    if w.people.len() < target_living {
        let homes: Vec<u32> = w.land.in_town(0, PlaceKind::Home).collect();
        let mut add_i = 0usize;
        while w.people.len() < target_living {
            let home = homes.get(add_i % homes.len().max(1)).copied();
            w.person(0, home);
            add_i += 1;
        }
    }
}

pub(crate) fn apply_age_buckets_to_world(w: &mut World, buckets: &[u32; 6]) {
    let mut b_idx = 0usize;
    let mut left = buckets[0];
    let ranges: [(u32, u32); 6] = [(5, 13), (18, 12), (30, 15), (45, 15), (60, 15), (75, 16)];
    for seq in 0..w.people.len() {
        let id = w.people[seq];
        while b_idx < 5 && left == 0 {
            b_idx += 1;
            left = buckets[b_idx];
        }
        let (base, span) = ranges[b_idx];
        let age = base + (seq as u32 % span);
        let p = w.who_mut(id);
        p.age = age;
        p.pension = age > 57;
        left = left.saturating_sub(1);
    }
}

pub(crate) fn make_bg_summary(seed: u64, quarter: usize, living: u64) -> CohortQuarterSummary {
    let q_seed = mix64(seed ^ (quarter as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let h = mix64(q_seed ^ 0x42);
    let per_person_cents = 75_000i64 + (h % 65_000) as i64;
    let total_money_cents = (living as i64).saturating_mul(per_person_cents);
    let age_buckets = age_buckets_for_living(living);
    let work_cap = working_age(&age_buckets);
    let emp_pct = 58 + ((h >> 16) % 14);
    let employed = work_cap.saturating_mul(emp_pct) / 100;
    let food_units = (living as i64).saturating_mul(9);
    let rough_x1000 = 80 + ((h >> 24) % 340) as u16;
    let wealth_gini_x1000 = 280 + ((h >> 32) % 180) as u32;
    let mood_x1000 = ((h >> 40) % 400) as i16 - 100;
    CohortQuarterSummary {
        living,
        total_money_cents,
        employed,
        births_total: 0,
        deaths_total: 0,
        crimes_total: 0,
        marriages_total: 0,
        food_units,
        seed: q_seed,
        age_buckets,
        wealth_gini_x1000,
        day_stamp: 0,
        delta_log_head: NO_DELTA,
        mood_x1000,
        rough_x1000,
    }
}

pub(crate) fn replay_causal_delta(
    w: &mut World,
    anchor: crate::living::life::Id,
    d: CausalDelta,
) {
    let what = match d.kind() {
        DeltaKind::Births => What::ChildBorn,
        DeltaKind::Deaths => What::Died,
        DeltaKind::Crimes => What::Stole,
        DeltaKind::Marriages => What::Married,
        DeltaKind::MigrationOut => What::MovedAway,
        DeltaKind::MigrationIn => What::MovedHere,
        DeltaKind::WageShift => What::PaysMore,
        DeltaKind::FoodHarvest => {
            if d.pop_delta() >= 0 {
                What::FoodCheap
            } else {
                What::FoodDear
            }
        }
    };
    let n = if d.money_delta() != 0 {
        d.money_delta()
    } else {
        i64::from(d.pop_delta())
    };
    w.note(what, anchor, None, None, 0, n);
}

/// Days per Tier-1 cohort year (shared by `step_bg_quarter` and snapshot aging).
const COHORT_YEAR_DAYS: u32 = 365;

/// Advances surviving citizens' ages and retirement transitions for every
/// Tier-1 year boundary crossed between `old_day` (exclusive) and `new_day`
/// (inclusive). Old-age mortality is intentionally omitted because Tier-1
/// background deaths are reconciled separately via `set_world_living`.
fn reconcile_elapsed_aging(w: &mut World, old_day: u32, new_day: u32) {
    let elapsed_years = (new_day / COHORT_YEAR_DAYS).saturating_sub(old_day / COHORT_YEAR_DAYS);
    if elapsed_years == 0 {
        return;
    }
    let people = w.people.clone();
    for id in people {
        if !w.beings[id as usize].alive || !w.is_person(id) {
            continue;
        }
        let retired_job = {
            let p = w.who_mut(id);
            p.age = p.age.saturating_add(elapsed_years);
            if p.age > 64 && !p.pension {
                p.pension = true;
                p.job.take()
            } else {
                None
            }
        };
        if let Some(j) = retired_job {
            w.jobs[j as usize].holder = None;
        }
    }
}

/// Rebases an unfolded [`World`] forward monotonically by whole multiples of `DAY`
/// so time-of-day routine phase (`w.now % DAY`) is preserved across multi-day
/// background jumps. Any remaining sub-day gap (`target_now - w.now < DAY`) is left
/// for the caller to advance smoothly through normal Tier-0 simulation after
/// accelerators and routes are attached.
pub(crate) fn rebase_world_forward(w: &mut World, target_now: u32, target_day: u32) {
    let old_now = w.now;
    if target_now <= old_now {
        return;
    }
    let whole_days = target_now.saturating_sub(old_now) / DAY;
    let dt = whole_days.saturating_mul(DAY);
    if dt > 0 {
        let rebased_now = old_now.saturating_add(dt);
        w.now = rebased_now;
        w.next_hour = (rebased_now / HOUR + 1).saturating_mul(HOUR);
        for b in &mut w.beings {
            b.felt = b.felt.saturating_add(dt).min(rebased_now);
            b.since = b.since.saturating_add(dt).min(rebased_now);
            b.until = b.until.saturating_add(dt);
            if let Some(trip) = b.trip.as_mut() {
                trip.left = trip.left.saturating_add(dt).min(rebased_now);
                trip.arrive = trip.arrive.saturating_add(dt).max(rebased_now);
            }
        }
        let rebased_day = rebased_now / DAY;
        for j in &mut w.jobs {
            if (j.settled > 0 || j.holder.is_some()) && j.settled < rebased_day {
                j.settled = rebased_day;
            }
        }
        let rebased: Vec<_> = w
            .alarms
            .drain()
            .map(|std::cmp::Reverse((at, stamp, id))| {
                std::cmp::Reverse((at.saturating_add(dt).max(rebased_now), stamp, id))
            })
            .collect();
        w.alarms = rebased.into();
    }
    if target_day > 0 {
        let cur_day = (w.now / DAY).min(target_day);
        for j in &mut w.jobs {
            if (j.settled > 0 || j.holder.is_some()) && j.settled < cur_day {
                j.settled = cur_day;
            }
        }
    }
}

/// Reconciles an unfolded snapshot [`World`] against its Tier-1 [`CohortQuarterSummary`],
/// advancing elapsed cohort years, adjusting living count, rebasing all temporal cursors
/// (`felt`, `since`, `until`, `trip.left`, `trip.arrive`, `j.settled`, `alarms`, and
/// circadian `w.now % DAY`) via [`rebase_world_forward`], replaying post-snapshot deltas
/// monotonically, and restoring exact market food and total conserved money.
fn hydrate_unfolded_snapshot(
    w: &mut World,
    rules: Rules,
    s: &CohortQuarterSummary,
    deltas: &[CausalDelta],
    goal_now: u32,
) {
    w.rules = rules;
    let old_now = w.now;
    let old_day = old_now / DAY;
    let effective_day = (goal_now / DAY).max(s.day_stamp);
    let snap_money = w.all_money();
    let snap_food = w.markets.first().map_or(0, |m| m.food.max(0.0) as i64);
    let snap_living = w
        .people
        .iter()
        .filter(|&&id| w.beings[id as usize].alive && w.is_person(id))
        .count() as u64;

    reconcile_elapsed_aging(w, old_day, effective_day);
    if snap_living != s.living {
        set_world_living(w, s.living as usize);
    }
    if goal_now > old_now {
        rebase_world_forward(w, goal_now, s.day_stamp);
    }
    if !deltas.is_empty() {
        let cur_now = w.now;
        let mut last_when = w
            .book
            .events
            .iter()
            .map(|e| e.when)
            .max()
            .unwrap_or(cur_now)
            .max(old_now);
        let day_cap = cur_now.max(last_when);
        if let Some(&anchor) = w.people.first() {
            for d in deltas {
                let ev_when = d
                    .day()
                    .min(s.day_stamp)
                    .saturating_mul(DAY)
                    .max(last_when)
                    .min(day_cap);
                w.now = ev_when;
                replay_causal_delta(w, anchor, *d);
                last_when = ev_when;
            }
        }
        w.now = cur_now;
    }
    if snap_food != s.food_units
        && let Some(m) = w.markets.first_mut()
    {
        m.food = s.food_units.max(0) as f32;
    }
    if w.all_money() != s.total_money_cents || snap_money != s.total_money_cents {
        set_world_total_money(w, s.total_money_cents);
    }
}

/// Materializes a Tier-1 [`CohortQuarterSummary`] into a live [`World`], restoring
/// an optional folded [`QuarterSnapshot`] losslessly (preserving citizen IDs, names,
/// ties, chronicle, and wealth) or cold-spawning a fresh quarter matching `s`.
pub(crate) fn hydrate_cohort_world(
    land: Land,
    rules: Rules,
    s: &CohortQuarterSummary,
    snap: Option<&QuarterSnapshot>,
    deltas: &[CausalDelta],
    target_now: u32,
) -> World {
    let day_now = s.day_stamp.saturating_mul(DAY);
    let goal_now = target_now.max(day_now);
    if let Some(snap) = snap {
        let mut w = World::unfold(land, &snap.bytes);
        hydrate_unfolded_snapshot(&mut w, rules, s, deltas, goal_now);
        w
    } else {
        let mut w = World::empty(land, s.seed);
        w.rules = rules;
        w.now = day_now;
        w.next_hour = (day_now / HOUR + 1).saturating_mul(HOUR);
        w.found(0);
        set_world_living(&mut w, s.living as usize);
        apply_age_buckets_to_world(&mut w, &s.age_buckets);
        if let Some(m) = w.markets.first_mut() {
            m.food = s.food_units.max(0) as f32;
        }
        let replay_start = deltas.len().saturating_sub(64);
        if let Some(&anchor) = w.people.first() {
            let mut last_when = 0u32;
            for d in &deltas[replay_start..] {
                let ev_when = d
                    .day()
                    .min(s.day_stamp)
                    .saturating_mul(DAY)
                    .max(last_when);
                w.now = ev_when;
                replay_causal_delta(&mut w, anchor, *d);
                last_when = ev_when;
            }
        }
        w.now = day_now;
        w.next_hour = (day_now / HOUR + 1).saturating_mul(HOUR);
        set_world_total_money(&mut w, s.total_money_cents);
        w
    }
}

/// Steps one background quarter forward by one day with pure integer arithmetic.
#[inline]
pub(crate) fn step_bg_quarter(
    q: usize,
    s: &mut CohortQuarterSummary,
    target_day: u32,
    out: &mut Vec<PendingDelta>,
) {
    let h0 = quarter_day_hash(s.seed, q, target_day);
    let h1 = mix64(h0 ^ 0x1111_1111_1111_1111);
    let h2 = mix64(h0 ^ 0x2222_2222_2222_2222);
    let h3 = mix64(h0 ^ 0x3333_3333_3333_3333);

    let start_living = s.living;
    let births = poisson_count(start_living, 3, h0);
    let living_after_births = start_living.saturating_add(births);
    let deaths = poisson_count(living_after_births, 3, h1).min(living_after_births);
    let end_living = living_after_births - deaths;

    s.living = end_living;
    s.births_total = s.births_total.saturating_add(births);
    s.deaths_total = s.deaths_total.saturating_add(deaths);

    if births > 0 {
        age_buckets_add(&mut s.age_buckets, 0, births);
        out.push(PendingDelta {
            quarter: q as u32,
            delta: CausalDelta::new(
                target_day,
                DeltaKind::Births,
                births.min(i32::MAX as u64) as i32,
                0,
            ),
        });
    }
    if deaths > 0 {
        age_buckets_sub(&mut s.age_buckets, [5, 4, 3, 2, 1, 0], deaths);
        out.push(PendingDelta {
            quarter: q as u32,
            delta: CausalDelta::new(
                target_day,
                DeltaKind::Deaths,
                -(deaths.min(i32::MAX as u64) as i32),
                0,
            ),
        });
    }
    if target_day > 0 && target_day.is_multiple_of(COHORT_YEAR_DAYS) && end_living > 0 {
        age_buckets_step_year(&mut s.age_buckets);
    }

    // Crime scales gently with roughness; marriages with living population.
    let crime_rate = 4 + u64::from(s.rough_x1000) / 50;
    let crimes = poisson_count(end_living, crime_rate, h2);
    if crimes > 0 {
        s.crimes_total = s.crimes_total.saturating_add(crimes);
        s.rough_x1000 = s.rough_x1000.saturating_add(crimes.min(8) as u16).min(1000);
        out.push(PendingDelta {
            quarter: q as u32,
            delta: CausalDelta::new(
                target_day,
                DeltaKind::Crimes,
                crimes.min(i32::MAX as u64) as i32,
                0,
            ),
        });
    } else if s.rough_x1000 > 50 && (h2 & 15) == 0 {
        s.rough_x1000 -= 1;
    }

    let marriages = poisson_count(end_living, 2, h3);
    if marriages > 0 {
        s.marriages_total = s.marriages_total.saturating_add(marriages);
        out.push(PendingDelta {
            quarter: q as u32,
            delta: CausalDelta::new(
                target_day,
                DeltaKind::Marriages,
                marriages.min(i32::MAX as u64) as i32,
                0,
            ),
        });
    }

    // Employment tracks working-age capacity with closed-loop integer drift.
    let work_cap = working_age(&s.age_buckets);
    let target_pct = 55 + ((h1 >> 32) % 20);
    let target_emp = work_cap.saturating_mul(target_pct) / 100;
    let emp_before = s.employed.min(end_living);
    let emp_next = if emp_before < target_emp {
        (emp_before + (target_emp - emp_before).div_ceil(8)).min(end_living)
    } else if emp_before > target_emp {
        emp_before.saturating_sub((emp_before - target_emp).div_ceil(8))
    } else {
        emp_before
    };
    s.employed = emp_next;

    // Food harvest & consumption (pure integer seasonal yield).
    let season_pct: i64 = match (target_day % 360) / 90 {
        0 => 110,
        1 => 130,
        2 => 120,
        _ => 75,
    };
    let grown = (emp_next as i64).saturating_mul(4).saturating_mul(season_pct) / 100;
    let eaten = (end_living as i64).saturating_mul(2);
    let food_delta = grown.saturating_sub(eaten);
    let food_cap = (end_living as i64).saturating_mul(45).max(1);
    s.food_units = s.food_units.saturating_add(food_delta).clamp(0, food_cap);

    // Emit weekly harvest/wage markers deterministically without flooding the log.
    if target_day % 7 == (q as u32) % 7 && end_living > 0 {
        let clamped_food_delta = food_delta.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        out.push(PendingDelta {
            quarter: q as u32,
            delta: CausalDelta::new(target_day, DeltaKind::FoodHarvest, clamped_food_delta, 0),
        });
        let emp_shift = (emp_next as i64 - emp_before as i64)
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        if emp_shift != 0 {
            s.wealth_gini_x1000 = if emp_shift > 0 {
                s.wealth_gini_x1000.saturating_sub(1)
            } else {
                s.wealth_gini_x1000.saturating_add(1).min(1000)
            };
            out.push(PendingDelta {
                quarter: q as u32,
                delta: CausalDelta::new(target_day, DeltaKind::WageShift, emp_shift, 0),
            });
        }
    }

    // Integer mood drift from food security, employment, and safety.
    let food_ok: i32 = if end_living == 0 || s.food_units >= (end_living as i64).saturating_mul(3) {
        120
    } else {
        -250
    };
    let emp_bonus: i32 = if work_cap == 0 {
        0
    } else {
        ((emp_next.saturating_mul(200) / work_cap) as i32) - 100
    };
    let crime_pen: i32 = (i32::from(s.rough_x1000) / 4) - if marriages > 0 { 40 } else { 0 };
    let eq_mood = (food_ok + emp_bonus - crime_pen).clamp(-1000, 1000);
    let cur_mood = i32::from(s.mood_x1000);
    s.mood_x1000 = (cur_mood + (eq_mood - cur_mood) / 8).clamp(-1000, 1000) as i16;
    s.day_stamp = target_day;
}

impl TwoTierCity {
    /// Creates a city of `total_quarters` quarters (~`people_per_quarter` each),
    /// keeping the first `initial_live_quarters` live in Tier 0 and the rest in Tier 1.
    pub fn new(
        seed: u64,
        total_quarters: usize,
        people_per_quarter: usize,
        initial_live_quarters: usize,
    ) -> Self {
        let homes = homes_for_quarter(people_per_quarter);
        let template_land = build_template_land(seed, homes);
        let live_n = initial_live_quarters.min(total_quarters);

        let mut summaries = Vec::with_capacity(total_quarters);
        let mut live = Vec::with_capacity(total_quarters);

        let mut initial_pop = 0u64;
        let mut expected_money_cents = 0i64;

        for q in 0..total_quarters {
            let q_seed = mix64(seed ^ (q as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            if q < live_n {
                let w = spawn_world(template_land.clone(), q_seed, 0);
                let s = summarize_world(&w, None, q_seed);
                initial_pop = initial_pop.saturating_add(s.living);
                expected_money_cents = expected_money_cents.saturating_add(s.total_money_cents);
                summaries.push(s);
                live.push(Some(Box::new(w)));
            } else {
                let s = make_bg_summary(seed, q, people_per_quarter as u64);
                initial_pop = initial_pop.saturating_add(s.living);
                expected_money_cents = expected_money_cents.saturating_add(s.total_money_cents);
                summaries.push(s);
                live.push(None);
            }
        }

        Self {
            seed,
            day: 0,
            template_land,
            summaries,
            live,
            snapshots: std::collections::BTreeMap::new(),
            delta_log: Vec::new(),
            delta_prev: Vec::new(),
            migrations: Vec::new(),
            worker_scratch: Vec::new(),
            worker_totals: Vec::new(),
            initial_pop,
            expected_pop: initial_pop,
            expected_money_cents,
            total_births: 0,
            total_deaths: 0,
        }
    }

    /// Creates a city hitting `target_people` across `total_quarters` quarters,
    /// placing the first `initial_live_quarters` live in Tier 0 and distributing
    /// the remaining population exactly across Tier 1.
    pub fn with_population(
        seed: u64,
        target_people: u64,
        people_per_quarter: usize,
        initial_live_quarters: usize,
    ) -> Self {
        let ppq = people_per_quarter.max(1);
        let total_quarters = (target_people as usize).div_ceil(ppq).max(1);
        let homes = homes_for_quarter(ppq);
        let template_land = build_template_land(seed, homes);
        let live_n = initial_live_quarters.min(total_quarters);

        let mut summaries = Vec::with_capacity(total_quarters);
        let mut live = Vec::with_capacity(total_quarters);
        let mut initial_pop = 0u64;
        let mut expected_money_cents = 0i64;

        let bg_n = total_quarters.saturating_sub(live_n);
        for q in 0..live_n {
            let q_seed = mix64(seed ^ (q as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let mut w = spawn_world(template_land.clone(), q_seed, 0);
            if bg_n == 0 {
                let base = target_people / live_n as u64;
                let extra = target_people % live_n as u64;
                let q_target = base + u64::from((q as u64) < extra);
                set_world_living(&mut w, q_target as usize);
            } else {
                let remaining = target_people.saturating_sub(initial_pop);
                if (w.people.len() as u64) > remaining {
                    set_world_living(&mut w, remaining as usize);
                }
            }
            let s = summarize_world(&w, None, q_seed);
            initial_pop = initial_pop.saturating_add(s.living);
            expected_money_cents = expected_money_cents.saturating_add(s.total_money_cents);
            summaries.push(s);
            live.push(Some(Box::new(w)));
        }

        let remaining = target_people.saturating_sub(initial_pop);
        let base_bg = if bg_n > 0 { remaining / bg_n as u64 } else { 0 };
        let extra_bg = if bg_n > 0 { remaining % bg_n as u64 } else { 0 };

        for i in 0..bg_n {
            let q = live_n + i;
            let pop = base_bg + u64::from((i as u64) < extra_bg);
            let s = make_bg_summary(seed, q, pop);
            initial_pop = initial_pop.saturating_add(s.living);
            expected_money_cents = expected_money_cents.saturating_add(s.total_money_cents);
            summaries.push(s);
            live.push(None);
        }

        Self {
            seed,
            day: 0,
            template_land,
            summaries,
            live,
            snapshots: std::collections::BTreeMap::new(),
            delta_log: Vec::new(),
            delta_prev: Vec::new(),
            migrations: Vec::new(),
            worker_scratch: Vec::new(),
            worker_totals: Vec::new(),
            initial_pop,
            expected_pop: initial_pop,
            expected_money_cents,
            total_births: 0,
            total_deaths: 0,
        }
    }

    /// Wraps existing live [`World`] instances as Tier-0 quarters.
    pub fn from_worlds(seed: u64, homes: usize, worlds: Vec<World>) -> Self {
        let template_land = build_template_land(seed, homes);
        let mut summaries = Vec::with_capacity(worlds.len());
        let mut live = Vec::with_capacity(worlds.len());
        let mut initial_pop = 0u64;
        let mut expected_money_cents = 0i64;
        let mut max_day = 0u32;

        for (q, w) in worlds.into_iter().enumerate() {
            let q_seed = mix64(seed ^ (q as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let s = summarize_world(&w, None, q_seed);
            max_day = max_day.max(s.day_stamp);
            initial_pop = initial_pop.saturating_add(s.living);
            expected_money_cents = expected_money_cents.saturating_add(s.total_money_cents);
            summaries.push(s);
            live.push(Some(Box::new(w)));
        }

        Self {
            seed,
            day: max_day,
            template_land,
            summaries,
            live,
            snapshots: std::collections::BTreeMap::new(),
            delta_log: Vec::new(),
            delta_prev: Vec::new(),
            migrations: Vec::new(),
            worker_scratch: Vec::new(),
            worker_totals: Vec::new(),
            initial_pop,
            expected_pop: initial_pop,
            expected_money_cents,
            total_births: 0,
            total_deaths: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.summaries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.summaries.is_empty()
    }

    #[inline]
    pub fn day(&self) -> u32 {
        self.day
    }

    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    #[inline]
    pub fn is_live(&self, q: usize) -> bool {
        self.live.get(q).is_some_and(Option::is_some)
    }

    #[inline]
    pub fn live_count(&self) -> usize {
        self.live.iter().filter(|s| s.is_some()).count()
    }

    #[inline]
    pub fn summary(&self, q: usize) -> &CohortQuarterSummary {
        &self.summaries[q]
    }

    #[inline]
    pub fn delta_log_len(&self) -> usize {
        self.delta_log.len()
    }

    #[inline]
    pub fn migrations(&self) -> &[MigrationRecord] {
        &self.migrations
    }

    /// Estimated RAM footprint of Tier 1 summaries, slot table, delta log, and migration ledger.
    pub fn estimated_tier1_bytes(&self) -> usize {
        self.summaries
            .len()
            .saturating_mul(core::mem::size_of::<CohortQuarterSummary>())
            .saturating_add(
                self.live
                    .len()
                    .saturating_mul(core::mem::size_of::<Option<Box<World>>>()),
            )
            .saturating_add(
                self.snapshots
                    .values()
                    .map(|s| s.bytes.len() + core::mem::size_of::<(usize, QuarterSnapshot)>())
                    .sum::<usize>(),
            )
            .saturating_add(
                self.delta_log
                    .len()
                    .saturating_mul(core::mem::size_of::<CausalDelta>()),
            )
            .saturating_add(
                self.delta_prev
                    .len()
                    .saturating_mul(core::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.migrations
                    .len()
                    .saturating_mul(core::mem::size_of::<MigrationRecord>()),
            )
    }

    /// Appends one [`CausalDelta`] linked to quarter `q`.
    #[inline]
    fn push_delta(&mut self, q: usize, delta: CausalDelta) {
        let prev = self.summaries[q].delta_log_head;
        let idx = self.delta_log.len() as u32;
        self.delta_log.push(delta);
        self.delta_prev.push(prev);
        self.summaries[q].delta_log_head = idx;
    }

    /// Returns quarter `q`'s recorded [`CausalDelta`] entries added after `since_head`
    /// in chronological order.
    fn quarter_deltas_since(&self, q: usize, since_head: u32) -> Vec<CausalDelta> {
        let mut out = Vec::new();
        let mut cur = self.summaries[q].delta_log_head;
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

    /// Returns quarter `q`'s recorded [`CausalDelta`] history in chronological order.
    pub fn quarter_deltas(&self, q: usize) -> Vec<CausalDelta> {
        self.quarter_deltas_since(q, NO_DELTA)
    }

    /// Compacts `delta_log` and `delta_prev` in-place to retain at most the
    /// newest `keep_per_quarter` entries per quarter, remapping every quarter's
    /// `delta_log_head`, every `delta_prev` back-link, and every stored
    /// snapshot's `delta_head` cursor so no index ever dangles. Returns the
    /// number of dropped old entries.
    pub fn compact_delta_log(&mut self, keep_per_quarter: usize) -> usize {
        let old_len = self.delta_log.len();
        if old_len == 0 {
            return 0;
        }

        if keep_per_quarter == 0 {
            self.delta_log.clear();
            self.delta_prev.clear();
            self.delta_log.shrink_to_fit();
            self.delta_prev.shrink_to_fit();
            for s in &mut self.summaries {
                s.delta_log_head = NO_DELTA;
            }
            for snap in self.snapshots.values_mut() {
                snap.delta_head = NO_DELTA;
            }
            return old_len;
        }

        // 1. Mark up to `keep_per_quarter` newest entries per quarter.
        let mut keep = vec![false; old_len];
        let mut kept_count = 0usize;
        for s in &self.summaries {
            let mut cur = s.delta_log_head;
            let mut taken = 0usize;
            while cur != NO_DELTA && taken < keep_per_quarter {
                let idx = cur as usize;
                if idx >= old_len || keep[idx] {
                    break;
                }
                keep[idx] = true;
                kept_count += 1;
                taken += 1;
                cur = self.delta_prev[idx];
            }
        }

        let dropped = old_len - kept_count;
        if dropped == 0 {
            return 0;
        }

        // 2. Compact `delta_log` and `delta_prev` in-place, preserving chronological
        //    index order, while recording old->new remappings.
        let mut remap = vec![NO_DELTA; old_len];
        let mut write = 0usize;
        for read in 0..old_len {
            if keep[read] {
                remap[read] = write as u32;
                if write != read {
                    self.delta_log[write] = self.delta_log[read];
                    self.delta_prev[write] = self.delta_prev[read];
                }
                write += 1;
            }
        }
        self.delta_log.truncate(write);
        self.delta_prev.truncate(write);
        self.delta_log.shrink_to_fit();
        self.delta_prev.shrink_to_fit();

        // 3. Remap every retained `delta_prev` link; links to dropped older
        //    nodes become `NO_DELTA`, cleanly terminating each chain.
        for prev in &mut self.delta_prev {
            let p = *prev;
            if p != NO_DELTA {
                *prev = remap.get(p as usize).copied().unwrap_or(NO_DELTA);
            }
        }

        // 4. Remap every quarter's `delta_log_head`.
        for s in &mut self.summaries {
            let head = s.delta_log_head;
            if head != NO_DELTA {
                s.delta_log_head = remap.get(head as usize).copied().unwrap_or(NO_DELTA);
            }
        }

        // 5. Remap every stored snapshot's `delta_head`. Retained cursors map
        //    to their new index (preventing duplicate replay); dropped older
        //    cursors map to `NO_DELTA` because every retained node in that
        //    quarter's chain occurred strictly after the snapshot.
        for snap in self.snapshots.values_mut() {
            let head = snap.delta_head;
            if head != NO_DELTA {
                snap.delta_head = remap.get(head as usize).copied().unwrap_or(NO_DELTA);
            }
        }

        dropped
    }

    /// Synchronizes `self.summaries[q]` and global birth/death counters with a live Tier-0 world.
    fn reconcile_live_summary(&mut self, q: usize, w: &World) {
        let prev = self.summaries[q];
        let mut next = summarize_world(w, Some(&prev), prev.seed);
        let diff = i128::from(next.living) - i128::from(prev.living);
        if diff > 0 {
            let d = diff as u64;
            next.births_total = next.births_total.saturating_add(d);
            self.total_births = self.total_births.saturating_add(d);
            self.expected_pop = self.expected_pop.saturating_add(d);
        } else if diff < 0 {
            let d = (-diff) as u64;
            next.deaths_total = next.deaths_total.saturating_add(d);
            self.total_deaths = self.total_deaths.saturating_add(d);
            self.expected_pop = self.expected_pop.saturating_sub(d);
        }
        self.summaries[q] = next;
    }

    /// Advances all Tier-1 background quarters deterministically by one day in parallel.
    ///
    /// Thread count does not affect results: every worker writes to disjoint
    /// summary chunks and pending deltas are merged in ascending quarter order.
    /// After initial warmup of worker scratch buffers, this performs zero heap
    /// allocations during the parallel step.
    pub fn step_day_background(&mut self, threads: usize) {
        let target_day = self.day.saturating_add(1);
        self.day = target_day;

        let n = self.summaries.len();
        if n == 0 {
            return;
        }
        let workers = effective_threads(threads).min(n);

        // Reuse per-worker scratch buffers so repeated days avoid heap allocs.
        if self.worker_scratch.len() < workers {
            self.worker_scratch.resize_with(workers, Vec::new);
        }
        if self.worker_totals.len() < workers {
            self.worker_totals.resize(workers, (0, 0));
        }
        for buf in &mut self.worker_scratch[..workers] {
            buf.clear();
        }
        for tot in &mut self.worker_totals[..workers] {
            *tot = (0, 0);
        }

        let mut total_births = 0u64;
        let mut total_deaths = 0u64;

        let summaries = self.summaries.as_mut_slice();
        let live = self.live.as_slice();
        let scratch = &mut self.worker_scratch[..workers];
        let totals = &mut self.worker_totals[..workers];

        if workers < 2 || n < 64 {
            let buf = &mut scratch[0];
            for (q, s) in summaries.iter_mut().enumerate() {
                if live[q].is_some() {
                    continue;
                }
                let b0 = s.births_total;
                let d0 = s.deaths_total;
                step_bg_quarter(q, s, target_day, buf);
                total_births = total_births.saturating_add(s.births_total - b0);
                total_deaths = total_deaths.saturating_add(s.deaths_total - d0);
            }
        } else {
            let chunk_size = n.div_ceil(workers);
            std::thread::scope(|scope| {
                for (w_idx, (((s_chunk, l_chunk), buf), tot)) in summaries
                    .chunks_mut(chunk_size)
                    .zip(live.chunks(chunk_size))
                    .zip(scratch.iter_mut())
                    .zip(totals.iter_mut())
                    .enumerate()
                {
                    let base_q = w_idx * chunk_size;
                    scope.spawn(move || {
                        let mut wb = 0u64;
                        let mut wd = 0u64;
                        for (off, (s, live_slot)) in s_chunk.iter_mut().zip(l_chunk).enumerate() {
                            if live_slot.is_some() {
                                continue;
                            }
                            let b0 = s.births_total;
                            let d0 = s.deaths_total;
                            step_bg_quarter(base_q + off, s, target_day, buf);
                            wb = wb.saturating_add(s.births_total - b0);
                            wd = wd.saturating_add(s.deaths_total - d0);
                        }
                        *tot = (wb, wd);
                    });
                }
            });
            for &(wb, wd) in totals.iter() {
                total_births = total_births.saturating_add(wb);
                total_deaths = total_deaths.saturating_add(wd);
            }
        }

        // Merge pending deltas in deterministic ascending worker/quarter order
        // while keeping each scratch Vec's capacity allocated across days.
        let pending_total: usize = scratch.iter().map(Vec::len).sum();
        self.delta_log.reserve(pending_total);
        self.delta_prev.reserve(pending_total);
        for w_idx in 0..workers {
            let mut buf = std::mem::take(&mut self.worker_scratch[w_idx]);
            for p in buf.drain(..) {
                self.push_delta(p.quarter as usize, p.delta);
            }
            self.worker_scratch[w_idx] = buf;
        }

        self.total_births = self.total_births.saturating_add(total_births);
        self.total_deaths = self.total_deaths.saturating_add(total_deaths);
        self.expected_pop = self
            .expected_pop
            .saturating_add(total_births)
            .saturating_sub(total_deaths);
    }

    /// Advances all live Tier-0 [`World`] instances by one full [`DAY`] in parallel
    /// and reconciles their summaries cleanly.
    pub fn step_day_foreground(&mut self, threads: usize) {
        let mut live_worlds: Vec<(usize, Box<World>)> = self
            .live
            .iter_mut()
            .enumerate()
            .filter_map(|(q, slot)| slot.take().map(|w| (q, w)))
            .collect();
        if live_worlds.is_empty() {
            return;
        }
        let workers = effective_threads(threads).min(live_worlds.len());
        if workers < 2 || live_worlds.len() < 2 {
            for (_, w) in &mut live_worlds {
                w.advance(DAY);
            }
        } else {
            let chunk_size = live_worlds.len().div_ceil(workers);
            std::thread::scope(|scope| {
                for chunk in live_worlds.chunks_mut(chunk_size) {
                    scope.spawn(move || {
                        for (_, w) in chunk {
                            w.advance(DAY);
                        }
                    });
                }
            });
        }
        for (q, w) in live_worlds {
            self.reconcile_live_summary(q, &w);
            self.live[q] = Some(w);
        }
    }

    /// Moves up to `count` living people and `money_cents` from quarter `from` to
    /// quarter `to`, strictly conserving global population and money across Tier 0
    /// and Tier 1. Returns `(moved_count, moved_money_cents)`.
    pub fn migrate(
        &mut self,
        from: usize,
        to: usize,
        count: u64,
        money_cents: i64,
    ) -> (u64, i64) {
        if from == to || from >= self.len() || to >= self.len() {
            return (0, 0);
        }
        // Reconcile any live source/destination first so summaries reflect live state.
        if let Some(w) = self.live[from].take() {
            self.reconcile_live_summary(from, &w);
            self.live[from] = Some(w);
        }
        if let Some(w) = self.live[to].take() {
            self.reconcile_live_summary(to, &w);
            self.live[to] = Some(w);
        }

        let avail_pop = self.summaries[from].living;
        let moved_pop = count.min(avail_pop);
        let avail_money = self.summaries[from].total_money_cents.max(0);
        let moved_money = money_cents.max(0).min(avail_money);

        if moved_pop == 0 && moved_money == 0 {
            return (0, 0);
        }

        // Source update.
        if let Some(w) = self.live[from].as_mut() {
            remove_people_bulk(w, moved_pop.min(usize::MAX as u64) as usize);
            let target_money = self.summaries[from]
                .total_money_cents
                .saturating_sub(moved_money);
            set_world_total_money(w, target_money);
            let prev = self.summaries[from];
            self.summaries[from] = summarize_world(w, Some(&prev), prev.seed);
        } else {
            let s = &mut self.summaries[from];
            s.living = s.living.saturating_sub(moved_pop);
            s.employed = s.employed.min(s.living);
            age_buckets_sub(&mut s.age_buckets, [2, 1, 3, 4, 0, 5], moved_pop);
            s.total_money_cents = s.total_money_cents.saturating_sub(moved_money);
        }

        // Destination update.
        if let Some(w) = self.live[to].as_mut() {
            let homes: Vec<u32> = w.land.in_town(0, PlaceKind::Home).collect();
            for i in 0..moved_pop {
                let home = homes.get(i as usize % homes.len().max(1)).copied();
                w.person(0, home);
            }
            let target_money = self.summaries[to]
                .total_money_cents
                .saturating_add(moved_money);
            set_world_total_money(w, target_money);
            let prev = self.summaries[to];
            self.summaries[to] = summarize_world(w, Some(&prev), prev.seed);
        } else {
            let s = &mut self.summaries[to];
            s.living = s.living.saturating_add(moved_pop);
            age_buckets_add(&mut s.age_buckets, 2, moved_pop);
            s.total_money_cents = s.total_money_cents.saturating_add(moved_money);
        }

        let pop_i32 = moved_pop.min(i32::MAX as u64) as i32;
        let day = self.day;
        self.push_delta(
            from,
            CausalDelta::new(day, DeltaKind::MigrationOut, -pop_i32, -moved_money),
        );
        self.push_delta(
            to,
            CausalDelta::new(day, DeltaKind::MigrationIn, pop_i32, moved_money),
        );
        self.migrations.push(MigrationRecord {
            day,
            from: from as u32,
            to: to as u32,
            count: moved_pop,
            money_cents: moved_money,
        });

        (moved_pop, moved_money)
    }

    /// Advances all Tier-1 quarters by one day (via [`Self::step_day_background`]),
    /// then performs two deterministic, strictly zero-sum inter-quarter coupling passes:
    ///
    /// 1. **Food trade:** Surplus Tier-1 quarters (`food_units > living * 6`) sell
    ///    exportable units to deficit Tier-1 quarters (`food_units < living * 4`) at
    ///    wholesale price (`290` cents/unit), strictly conserving city-wide
    ///    `sum(food_units)` and `sum(total_money_cents)`.
    /// 2. **Opportunity-driven migration:** Moves residents (with proportional wealth)
    ///    via [`Self::migrate`] from distressed/high-unemployment/shortage Tier-1
    ///    quarters to prosperous, food-secure Tier-1 quarters while keeping
    ///    [`ConservationCheck::is_exact`].
    pub fn step_day_coupled(&mut self, threads: usize) -> CoupledDayStats {
        const FOOD_UNIT_PRICE_CENTS: i64 = 290;
        const NEED_MEALS_PER_CAP: i64 = 4;
        const SURPLUS_MEALS_PER_CAP: i64 = 6;
        const SAFE_DEST_MEALS_PER_CAP: i64 = 3;
        const MIN_OPPORTUNITY_GAP: i64 = 150;

        self.step_day_background(threads);
        if self.summaries.len() < 2 {
            return CoupledDayStats::default();
        }

        let mut stats = CoupledDayStats::default();
        let day = self.day;

        // 1. Strictly zero-sum inter-quarter food-trade pass across Tier-1 quarters.
        let mut sellers: Vec<(usize, u64)> = Vec::new();
        let mut buyers: Vec<(usize, u64)> = Vec::new();
        for (q, s) in self.summaries.iter().enumerate() {
            if self.live[q].is_some() || s.living == 0 {
                continue;
            }
            let living_i64 = s.living.min(i64::MAX as u64) as i64;
            let surplus_floor = living_i64.saturating_mul(SURPLUS_MEALS_PER_CAP);
            let need_floor = living_i64.saturating_mul(NEED_MEALS_PER_CAP);
            if s.food_units > surplus_floor {
                sellers.push((q, (s.food_units - surplus_floor) as u64));
            } else if s.food_units < need_floor && s.total_money_cents >= FOOD_UNIT_PRICE_CENTS {
                let need = need_floor.saturating_sub(s.food_units.max(0));
                if need > 0 {
                    buyers.push((q, need as u64));
                }
            }
        }
        sellers.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        buyers.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut si = 0usize;
        let mut bi = 0usize;
        let mut seller_rem = sellers.first().map_or(0, |&(_, amt)| amt);
        let mut buyer_rem = buyers.first().map_or(0, |&(_, amt)| amt);
        while si < sellers.len() && bi < buyers.len() {
            if seller_rem == 0 {
                si += 1;
                seller_rem = sellers.get(si).map_or(0, |&(_, amt)| amt);
                continue;
            }
            if buyer_rem == 0 {
                bi += 1;
                buyer_rem = buyers.get(bi).map_or(0, |&(_, amt)| amt);
                continue;
            }

            let sq = sellers[si].0;
            let bq = buyers[bi].0;
            let buyer_cash = self.summaries[bq].total_money_cents.max(0);
            let max_affordable = (buyer_cash / FOOD_UNIT_PRICE_CENTS) as u64;
            let seller_cash = self.summaries[sq].total_money_cents;
            let max_seller_room = if seller_cash >= 0 {
                ((i64::MAX - seller_cash) / FOOD_UNIT_PRICE_CENTS) as u64
            } else {
                (i64::MAX / FOOD_UNIT_PRICE_CENTS) as u64
            };
            let qty = seller_rem
                .min(buyer_rem)
                .min(max_affordable)
                .min(max_seller_room);
            if qty == 0 {
                if max_affordable == 0 {
                    bi += 1;
                    buyer_rem = buyers.get(bi).map_or(0, |&(_, amt)| amt);
                } else {
                    si += 1;
                    seller_rem = sellers.get(si).map_or(0, |&(_, amt)| amt);
                }
                continue;
            }

            let qty_i64 = qty as i64;
            let value_cents = qty_i64 * FOOD_UNIT_PRICE_CENTS;
            self.summaries[sq].food_units -= qty_i64;
            self.summaries[bq].food_units += qty_i64;
            self.summaries[sq].total_money_cents += value_cents;
            self.summaries[bq].total_money_cents -= value_cents;

            let qty_i32 = qty.min(i32::MAX as u64) as i32;
            self.push_delta(
                bq,
                CausalDelta::new(day, DeltaKind::FoodHarvest, qty_i32, -value_cents),
            );
            self.push_delta(
                sq,
                CausalDelta::new(day, DeltaKind::WageShift, 0, value_cents),
            );

            stats.food_traded_units = stats.food_traded_units.saturating_add(qty);
            stats.trade_value_cents = stats.trade_value_cents.saturating_add(value_cents);
            seller_rem -= qty;
            buyer_rem -= qty;
            if seller_rem == 0 {
                si += 1;
                seller_rem = sellers.get(si).map_or(0, |&(_, amt)| amt);
            }
            if buyer_rem == 0 {
                bi += 1;
                buyer_rem = buyers.get(bi).map_or(0, |&(_, amt)| amt);
            }
        }

        // 2. Deterministic opportunity-driven migration pass across Tier-1 quarters.
        let mut ranked: Vec<(i64, usize)> = Vec::new();
        for (q, s) in self.summaries.iter().enumerate() {
            if self.live[q].is_some() || s.living == 0 {
                continue;
            }
            let work_cap = working_age(&s.age_buckets);
            let emp_x1000 = if work_cap > 0 {
                (s.employed.min(work_cap).saturating_mul(1000) / work_cap) as i64
            } else {
                500
            };
            let food_per_cap_x100 = s
                .food_units
                .max(0)
                .saturating_mul(100)
                / (s.living.min(i64::MAX as u64) as i64);
            let food_score = if food_per_cap_x100 < 300 {
                -400 + food_per_cap_x100
            } else {
                (food_per_cap_x100 - 300).min(600) / 3
            };
            let score = emp_x1000 + food_score - i64::from(s.rough_x1000) / 2;
            ranked.push((score, q));
        }
        ranked.sort_unstable();

        if ranked.len() >= 2 {
            let mut lo = 0usize;
            let mut hi = ranked.len() - 1;
            while lo < hi {
                let (lo_score, src_q) = ranked[lo];
                let (hi_score, dst_q) = ranked[hi];
                if hi_score - lo_score < MIN_OPPORTUNITY_GAP {
                    break;
                }
                let dst = self.summaries[dst_q];
                let dst_living_i64 = dst.living.min(i64::MAX as u64) as i64;
                if dst.food_units < dst_living_i64.saturating_mul(SAFE_DEST_MEALS_PER_CAP) {
                    hi -= 1;
                    continue;
                }
                let src = self.summaries[src_q];
                if src.living <= 1 {
                    lo += 1;
                    continue;
                }
                let gap = (hi_score - lo_score) as u64;
                let rate_bps = (gap.saturating_sub(100) / 5).clamp(10, 200);
                let want = (src.living.saturating_mul(rate_bps) / 10_000).max(1);
                let count = want.min(src.living - 1);
                let per_cap = src.total_money_cents.max(0)
                    / (src.living.min(i64::MAX as u64) as i64);
                let carry_money = per_cap
                    .saturating_mul(count.min(i64::MAX as u64) as i64)
                    .min(src.total_money_cents.max(0));
                let (moved, _) = self.migrate(src_q, dst_q, count, carry_money);
                stats.migrants_moved = stats
                    .migrants_moved
                    .saturating_add(moved.min(u64::from(u32::MAX)) as u32);
                lo += 1;
                hi -= 1;
            }
        }

        stats
    }

    /// Lazily materializes a Tier-1 quarter into a live Tier-0 [`World`].
    ///
    /// If the quarter was previously visited and unvisited, restores the exact
    /// folded [`World`] snapshot (preserving citizen names, IDs, ties, chronicle,
    /// wealth, and circadian time-of-day phase), rebases all temporal cursors
    /// forward via [`rebase_world_forward`], and applies only subsequent Tier-1
    /// deltas monotonically. On a cold first visit, delegates to
    /// [`hydrate_cohort_world`] to match `living` and `total_money_cents` and
    /// replay its [`CausalDelta`] history.
    pub fn visit_quarter(&mut self, q: usize) -> &mut World {
        assert!(
            q < self.summaries.len(),
            "quarter index {q} out of range (len={})",
            self.summaries.len()
        );
        if self.live[q].is_none() {
            let s = self.summaries[q];
            let default_rules = Rules {
                keeps: Some(5),
                ..Default::default()
            };
            let w = if let Some(snap) = self.snapshots.remove(&q) {
                let new_deltas = self.quarter_deltas_since(q, snap.delta_head);
                let mut w = World::unfold(self.template_land.clone(), &snap.bytes);
                let rules = w.rules;
                let goal_now = s
                    .day_stamp
                    .saturating_mul(DAY)
                    .saturating_add(w.now % DAY);
                hydrate_unfolded_snapshot(&mut w, rules, &s, &new_deltas, goal_now);
                w
            } else {
                let deltas = self.quarter_deltas(q);
                let target_now = s.day_stamp.saturating_mul(DAY);
                hydrate_cohort_world(
                    self.template_land.clone(),
                    default_rules,
                    &s,
                    None,
                    &deltas,
                    target_now,
                )
            };

            self.live[q] = Some(Box::new(w));
        }
        self.live[q]
            .as_deref_mut()
            .expect("quarter was just materialized")
    }

    /// Summarizes a live Tier-0 quarter back into Tier 1, conserving population
    /// and money exactly and storing a lossless folded snapshot so a subsequent
    /// [`TwoTierCity::visit_quarter`] restores citizen identity, ties, and
    /// chronicle intact.
    pub fn unvisit_quarter(&mut self, q: usize) {
        if q >= self.live.len() {
            return;
        }
        if let Some(w) = self.live[q].take() {
            self.reconcile_live_summary(q, &w);
            let folded = w.fold();
            let delta_head = self.summaries[q].delta_log_head;
            self.snapshots.insert(
                q,
                QuarterSnapshot {
                    bytes: folded.into_boxed_slice(),
                    delta_head,
                },
            );
        }
    }

    /// Verifies exact integer conservation of population and money across Tier 0 + Tier 1.
    pub fn conservation_invariants(&self) -> ConservationCheck {
        let mut total_living = 0u64;
        let mut total_money_i128 = 0i128;

        for (q, s) in self.summaries.iter().enumerate() {
            if let Some(w) = self.live[q].as_deref() {
                let live_pop = w
                    .people
                    .iter()
                    .filter(|&&id| w.beings[id as usize].alive && w.is_person(id))
                    .count() as u64;
                total_living = total_living.saturating_add(live_pop);
                total_money_i128 += i128::from(w.all_money());
            } else {
                total_living = total_living.saturating_add(s.living);
                total_money_i128 += i128::from(s.total_money_cents);
            }
        }

        let pop_err = (i128::from(total_living) - i128::from(self.expected_pop))
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        let total_money_cents =
            total_money_i128.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        let money_err_cents = (total_money_i128 - i128::from(self.expected_money_cents))
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        let ledger_expected = i128::from(self.initial_pop) + i128::from(self.total_births)
            - i128::from(self.total_deaths);
        let ledger_balanced = ledger_expected == i128::from(total_living);

        ConservationCheck {
            total_living,
            expected_living: self.expected_pop,
            pop_err,
            total_money_cents,
            expected_money_cents: self.expected_money_cents,
            money_err_cents,
            total_births: self.total_births,
            total_newcomers: 0,
            total_deaths: self.total_deaths,
            ledger_balanced,
        }
    }

    /// Deterministic hash across all summaries and delta records for parity checks.
    pub fn state_hash(&self) -> u64 {
        let mut h = self.seed ^ u64::from(self.day).wrapping_mul(0x517c_c1b7_2722_0a95);
        for s in &self.summaries {
            h = mix64(h ^ s.living);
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
        }
        h = mix64(h ^ self.delta_log.len() as u64);
        for d in &self.delta_log {
            h = mix64(h ^ d.money_delta as u64);
            h = mix64(h ^ u64::from(d.pop_delta as u32) ^ (u64::from(d.day_and_kind) << 32));
        }
        h
    }
}

fn run_scale_bench(
    seed: u64,
    target_people: u64,
    people_per_quarter: usize,
    live_quarters: usize,
    days: u32,
    threads: usize,
    max_ms_per_day: f64,
) -> M4ScaleMetrics {
    let mut city = TwoTierCity::with_population(seed, target_people, people_per_quarter, live_quarters);

    // Warm up worker scratch buffers before timing.
    let mut bg_ns = 0u128;
    let mut fg_ns = 0u128;
    for _ in 0..days {
        let t_bg = Instant::now();
        city.step_day_background(threads);
        bg_ns += t_bg.elapsed().as_nanos();

        let t_fg = Instant::now();
        city.step_day_foreground(threads);
        fg_ns += t_fg.elapsed().as_nanos();
    }

    let check = city.conservation_invariants();
    let bg_ms_per_day = bg_ns as f64 / 1_000_000.0 / f64::from(days.max(1));
    let tier0_ms_per_day = fg_ns as f64 / 1_000_000.0 / f64::from(days.max(1));
    let ms_per_day = bg_ms_per_day + tier0_ms_per_day;
    let total_ram_bytes = city.estimated_tier1_bytes();
    let bytes_per_person = total_ram_bytes as f64 / check.total_living.max(1) as f64;

    // Determinism check: identical city stepped with 1 thread produces identical hash.
    let mut city_ref =
        TwoTierCity::with_population(seed, target_people, people_per_quarter, live_quarters);
    let mut city_par =
        TwoTierCity::with_population(seed, target_people, people_per_quarter, live_quarters);
    for _ in 0..days {
        city_ref.step_day_background(1);
        city_par.step_day_background(threads);
    }
    let determinism_match = city_ref.state_hash() == city_par.state_hash();

    let pass = ms_per_day <= max_ms_per_day
        && check.pop_err == 0
        && check.money_err_cents == 0
        && check.ledger_balanced
        && determinism_match;

    M4ScaleMetrics {
        target_people,
        total_living_after: check.total_living,
        total_quarters: city.len(),
        tier0_quarters: city.live_count(),
        tier1_quarters: city.len().saturating_sub(city.live_count()),
        days_stepped: days,
        ms_per_day,
        bg_ms_per_day,
        tier0_ms_per_day,
        total_ram_bytes,
        bytes_per_person,
        delta_log_entries: city.delta_log_len(),
        pop_conservation_err: check.pop_err,
        money_conservation_err_cents: check.money_err_cents,
        ledger_balanced: check.ledger_balanced,
        determinism_match,
        pass,
    }
}

/// Runs the Moonshot #4 benchmark at 1,200,000 and 10,000,000 people plus a
/// live lazy-materialization (`visit_quarter` -> `advance(DAY)` -> `unvisit_quarter`)
/// latency and conservation probe.
pub fn bench_m4(threads: usize) -> M4Report {
    let eff_threads = effective_threads(threads);
    let seed = 0x4D34_4C4F_445F_0004u64;

    let scale_1_2m = run_scale_bench(seed, 1_200_000, 300, 4, 3, eff_threads, 750.0);
    let scale_10m = run_scale_bench(seed ^ 0xA5A5, 10_000_000, 300, 4, 3, eff_threads, 1500.0);

    // Measure lazy hydration & round-trip unvisit after 30 background days.
    let mut probe = TwoTierCity::with_population(seed ^ 0x77, 1_200_000, 300, 4);
    for _ in 0..30 {
        probe.step_day_background(eff_threads);
    }
    let q_visit = 100usize;
    let t_visit = Instant::now();
    {
        let w = probe.visit_quarter(q_visit);
        w.advance(DAY);
    }
    let hydrate_visit_ms = t_visit.elapsed().as_nanos() as f64 / 1_000_000.0;
    let t_unvisit = Instant::now();
    probe.unvisit_quarter(q_visit);
    let roundtrip_unvisit_ms = t_unvisit.elapsed().as_nanos() as f64 / 1_000_000.0;
    let probe_check = probe.conservation_invariants();

    let pop_conservation_err = scale_1_2m
        .pop_conservation_err
        .abs()
        .max(scale_10m.pop_conservation_err.abs())
        .max(probe_check.pop_err.abs());
    let money_conservation_err_cents = scale_1_2m
        .money_conservation_err_cents
        .abs()
        .max(scale_10m.money_conservation_err_cents.abs())
        .max(probe_check.money_err_cents.abs());
    let determinism_match = scale_1_2m.determinism_match && scale_10m.determinism_match;

    let verdict = if scale_1_2m.pass
        && scale_10m.pass
        && pop_conservation_err == 0
        && money_conservation_err_cents == 0
        && probe_check.ledger_balanced
        && determinism_match
    {
        "PASS"
    } else {
        "KILL"
    };

    M4Report {
        summary_bytes: core::mem::size_of::<CohortQuarterSummary>(),
        delta_bytes: core::mem::size_of::<CausalDelta>(),
        threads: eff_threads,
        scale_1_2m,
        scale_10m,
        hydrate_visit_ms,
        roundtrip_unvisit_ms,
        money_conservation_err_cents,
        pop_conservation_err,
        determinism_match,
        verdict,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_and_delta_sizes_are_compact() {
        assert!(core::mem::size_of::<CohortQuarterSummary>() <= 128);
        assert_eq!(core::mem::size_of::<CohortQuarterSummary>(), 112);
        assert_eq!(core::mem::size_of::<CausalDelta>(), 16);

        let d = CausalDelta::new(12_345, DeltaKind::MigrationOut, -42, -9_876_543_210);
        assert_eq!(d.day(), 12_345);
        assert_eq!(d.kind(), DeltaKind::MigrationOut);
        assert_eq!(d.pop_delta(), -42);
        assert_eq!(d.money_delta(), -9_876_543_210);
    }

    #[test]
    fn determinism_across_runs_and_thread_counts() {
        let mut a = TwoTierCity::new(99, 256, 300, 0);
        let mut b = TwoTierCity::new(99, 256, 300, 0);
        let mut c = TwoTierCity::new(99, 256, 300, 0);

        for _ in 0..30 {
            a.step_day_background(1);
            b.step_day_background(1);
            c.step_day_background(4);
        }

        assert_eq!(a.state_hash(), b.state_hash());
        assert_eq!(a.state_hash(), c.state_hash());
        assert_eq!(a.delta_log_len(), c.delta_log_len());
        assert!(a.conservation_invariants().is_exact());
        assert!(c.conservation_invariants().is_exact());
    }

    #[test]
    fn exact_conservation_across_30_days_migrations_and_visit_roundtrips() {
        let mut city = TwoTierCity::new(42, 40, 300, 2);
        let init_check = city.conservation_invariants();
        assert!(init_check.is_exact());
        let expected_money = init_check.expected_money_cents;

        for day in 0..30 {
            city.step_day_background(4);
            // Exercise all 4 migration directions: T1->T1, T0->T1, T1->T0, T0->T0.
            match day % 4 {
                0 => {
                    city.migrate(5, 6, 7, 125_000);
                }
                1 => {
                    city.migrate(0, 7, 4, 80_000);
                }
                2 => {
                    city.migrate(8, 1, 5, 95_000);
                }
                _ => {
                    city.migrate(0, 1, 2, 40_000);
                }
            }
            let c = city.conservation_invariants();
            assert!(c.is_exact(), "conservation drift on day {day}: {c:?}");
            assert_eq!(c.total_money_cents, expected_money);
        }

        // Visit a Tier-1 quarter, step it live, then unvisit back into Tier 1.
        let target_q = 12usize;
        let pre_living = city.summary(target_q).living;
        let pre_money = city.summary(target_q).total_money_cents;
        {
            let w = city.visit_quarter(target_q);
            assert_eq!(w.people.len() as u64, pre_living);
            assert_eq!(w.all_money(), pre_money);
            w.advance(DAY);
            assert_eq!(w.all_money(), pre_money);
        }
        assert!(city.is_live(target_q));
        // Direct `w.advance(DAY)` may introduce live births/deaths before reconciliation,
        // while money remains strictly conserved at every instant.
        let mid_check = city.conservation_invariants();
        assert_eq!(mid_check.money_err_cents, 0, "mid-visit money drift: {mid_check:?}");

        city.unvisit_quarter(target_q);
        assert!(!city.is_live(target_q));
        let post_check = city.conservation_invariants();
        assert!(post_check.is_exact(), "post-unvisit drift: {post_check:?}");
        assert_eq!(post_check.total_money_cents, expected_money);
        assert_eq!(city.summary(target_q).total_money_cents, pre_money);
    }

    #[test]
    fn zero_population_and_zero_money_never_overflow_or_underflow() {
        let mut city = TwoTierCity::with_population(7, 0, 300, 0);
        // Set all quarters strictly empty & penniless.
        for s in &mut city.summaries {
            s.living = 0;
            s.total_money_cents = 0;
            s.employed = 0;
            s.food_units = 0;
            s.age_buckets = [0; 6];
        }
        city.expected_money_cents = 0;
        city.expected_pop = 0;
        city.initial_pop = 0;

        for _ in 0..10 {
            city.step_day_background(2);
        }
        assert_eq!(city.migrate(0, 0, 100, 50_000), (0, 0));

        // Add a second empty quarter to check cross-quarter clamped migration.
        city.summaries.push(CohortQuarterSummary {
            seed: 123,
            ..Default::default()
        });
        city.live.push(None);
        assert_eq!(city.migrate(0, 1, 500, 999_999), (0, 0));

        let c = city.conservation_invariants();
        assert!(c.is_exact());
        assert_eq!(c.total_living, 0);
        assert_eq!(c.total_money_cents, 0);

        // Hydrate and unvisit an empty, penniless quarter safely.
        {
            let w = city.visit_quarter(0);
            assert_eq!(w.people.len(), 0);
            assert_eq!(w.all_money(), 0);
            w.advance(HOUR);
        }
        city.unvisit_quarter(0);
        assert!(city.conservation_invariants().is_exact());
    }

    #[test]
    fn delta_log_replays_in_chronological_order_on_visit() {
        let mut city = TwoTierCity::new(314, 4, 300, 0);
        city.step_day_background(1);
        city.migrate(1, 2, 10, 50_000);
        city.step_day_background(1);
        city.migrate(1, 2, 5, 25_000);

        let deltas = city.quarter_deltas(1);
        assert!(deltas.len() >= 2);
        for pair in deltas.windows(2) {
            assert!(pair[0].day() <= pair[1].day());
        }

        let w = city.visit_quarter(1);
        assert!(w.book.events.known() >= 2);
        assert_eq!(w.all_money(), city.summary(1).total_money_cents);
    }

    #[test]
    fn with_population_enforces_exact_target_for_live_quarters() {
        for (target, ppq, live_q) in [
            (0u64, 300usize, 1usize),
            (10, 300, 1),
            (300, 300, 1),
            (350, 300, 1),
            (450, 300, 2),
        ] {
            let city = TwoTierCity::with_population(42, target, ppq, live_q);
            let check = city.conservation_invariants();
            assert!(
                check.is_exact(),
                "target={target} ppq={ppq} live_q={live_q}: {check:?}"
            );
            assert_eq!(
                check.total_living, target,
                "target={target} ppq={ppq} live_q={live_q}: got {}",
                check.total_living
            );
        }
    }

    #[test]
    fn gini_computation_handles_edge_cases() {
        assert_eq!(compute_gini_x1000(vec![]), 0);
        assert_eq!(compute_gini_x1000(vec![0, 0, 0]), 0);
        assert_eq!(compute_gini_x1000(vec![100, 100, 100, 100]), 0);
        let skewed = compute_gini_x1000(vec![0, 0, 0, 1_000_000]);
        assert!((740..=760).contains(&skewed), "got {skewed}");
    }

    #[test]
    fn visit_unvisit_visit_preserves_identity_ties_chronicle_and_wealth() {
        let mut city = TwoTierCity::new(77, 4, 120, 0);
        city.step_day_background(1);
        let q = 2usize;

        let capture = |w: &World| {
            let people: Vec<_> = w
                .people
                .iter()
                .map(|&id| {
                    let p = w.who(id);
                    let ties: Vec<_> = p.ties.iter().map(|t| (t.who, t.like, t.trust)).collect();
                    (id, w.beings[id as usize].name.clone(), p.money, ties)
                })
                .collect();
            let events: Vec<_> = w
                .book
                .events
                .iter()
                .map(|e| (e.when, e.what as u16, e.who, e.other, e.place, e.cause, e.n))
                .collect();
            (w.now, w.next_hour, w.all_money(), people, events)
        };

        let before = {
            let w = city.visit_quarter(q);
            w.advance(DAY);
            capture(w)
        };
        city.unvisit_quarter(q);
        assert!(!city.is_live(q));
        assert!(city.conservation_invariants().is_exact());
        assert!(city.snapshots.contains_key(&q), "folded snapshot stored");

        let after = {
            let w = city.visit_quarter(q);
            capture(w)
        };
        assert_eq!(after.0, before.0, "now mismatch");
        assert_eq!(after.1, before.1, "next_hour mismatch");
        assert_eq!(after.2, before.2, "all_money mismatch");
        assert_eq!(after.4, before.4, "chronicle events mismatch");
        assert_eq!(after.3.len(), before.3.len(), "people count mismatch");
        for (a, b) in after.3.iter().zip(before.3.iter()) {
            assert_eq!(a.0, b.0, "person id mismatch");
            assert_eq!(a.1, b.1, "person name mismatch");
            assert_eq!(a.2, b.2, "person money mismatch");
            assert_eq!(a.3.len(), b.3.len(), "tie count mismatch for id={}", a.0);
            for (ta, tb) in a.3.iter().zip(b.3.iter()) {
                assert_eq!(ta.0, tb.0, "tie target id mismatch for id={}", a.0);
                // `World::pack()` quantizes `like` (`both`: 8-bit) and `trust` (`halves`: 4-bit).
                assert!(
                    (ta.1 - tb.1).abs() <= (1.0 / 127.0 + 1e-5)
                        && (ta.2 - tb.2).abs() <= (1.0 / 15.0 + 1e-5),
                    "tie values drifted beyond pack quantization for id={}->{}: {ta:?} vs {tb:?}",
                    a.0,
                    ta.0
                );
            }
        }

        // Second roundtrip preserves identity, ties, chronicle, and wealth.
        city.unvisit_quarter(q);
        assert!(!city.snapshots.get(&q).expect("folded snapshot 2").bytes.is_empty());
        let after2 = capture(city.visit_quarter(q));
        assert_eq!(after2.0, before.0);
        assert_eq!(after2.1, before.1);
        assert_eq!(after2.2, before.2);
        assert_eq!(after2.4, before.4);
        assert_eq!(after2.3.len(), before.3.len());
        for (a, b) in after2.3.iter().zip(before.3.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1, b.1);
            assert_eq!(a.2, b.2);
            assert_eq!(a.3.len(), b.3.len());
            for (ta, tb) in a.3.iter().zip(b.3.iter()) {
                assert_eq!(ta.0, tb.0);
            }
        }
    }

    #[test]
    fn snapshot_revisit_after_background_days_rebases_alarms_monotonically() {
        let mut city = TwoTierCity::with_population(42, 6_000, 300, 2);
        let q = 7usize;
        {
            let w = city.visit_quarter(q);
            w.advance(DAY);
        }
        city.unvisit_quarter(q);
        // Advance 7 background days so s.day_stamp > snap_day and physiological
        // starvation would occur if `b.felt` were not rebased.
        for _ in 0..7 {
            city.step_day_background(2);
        }
        let target_day = city.summary(q).day_stamp;
        let target_now = target_day.saturating_mul(DAY);
        let w = city.visit_quarter(q);
        assert!(w.now >= target_now, "visit must start at target_now");
        let alive_ids: Vec<_> = w
            .people
            .iter()
            .copied()
            .filter(|&id| w.beings[id as usize].alive && w.is_person(id))
            .collect();
        assert!(!alive_ids.is_empty());
        for &id in &alive_ids {
            let felt = w.beings[id as usize].felt;
            assert!(
                target_now.saturating_sub(felt) <= DAY,
                "being {id} felt timestamp {felt} lagged >1 day behind target_now {target_now}"
            );
        }
        let health_before: Vec<_> = alive_ids
            .iter()
            .map(|&id| (id, w.beings[id as usize].health))
            .collect();
        for (id, hp_before) in health_before {
            w.feel(id);
            let hp_after = w.beings[id as usize].health;
            assert!(
                hp_before - hp_after < 0.15 && (hp_before <= 0.2 || w.beings[id as usize].alive),
                "being {id} took sudden background starvation on first feel(): {hp_before} -> {hp_after}"
            );
        }
        let min_alarm = w.alarms.peek().map(|r| r.0.0);
        if let Some(a) = min_alarm {
            assert!(
                a >= target_now,
                "unfolded alarm {a} rewound before target_now {target_now}"
            );
        }
        let prev_max_when = w
            .book
            .events
            .iter()
            .map(|e| e.when)
            .max()
            .unwrap_or(0);
        let ev_before = w.book.events.len();
        w.advance(DAY);
        assert_eq!(w.now, target_now + DAY, "clock must advance cleanly forward");
        for ev in w.book.events.iter().skip(ev_before) {
            assert!(
                ev.when >= prev_max_when,
                "chronicle event timestamp {} regressed below {}",
                ev.when,
                prev_max_when
            );
        }
    }

    #[test]
    fn snapshot_revisit_replays_same_day_migration_and_restores_food() {
        let mut city = TwoTierCity::with_population(77, 6_000, 300, 2);
        city.step_day_background(2);
        let q = 3usize;
        let ev_before = {
            let w = city.visit_quarter(q);
            w.book.events.len()
        };
        city.unvisit_quarter(q);

        // Same-day migration (`d.day() == snap_day == 1`, zero extra `step_day_background` calls).
        let (moved, _) = city.migrate(q, 4, 5, 10_000);
        assert!(moved > 0, "migration should move citizens");
        let ev_after_first = {
            let w = city.visit_quarter(q);
            let moved_away = w.book.events[ev_before..]
                .iter()
                .filter(|e| e.what == What::MovedAway)
                .count();
            assert_eq!(moved_away, 1, "same-day MigrationOut must replay on snapshot revisit");
            w.book.events.len()
        };
        // A second roundtrip with no new deltas must not duplicate the replayed delta.
        city.unvisit_quarter(q);
        {
            let w = city.visit_quarter(q);
            assert_eq!(
                w.book.events.len(),
                ev_after_first,
                "delta cursor must prevent duplicate replay"
            );
        }
        city.unvisit_quarter(q);

        // Background food changes must be restored onto the unfolded market.
        city.summaries[q].food_units = 123;
        let w = city.visit_quarter(q);
        let food = w.markets.first().map(|m| m.food);
        assert_eq!(food, Some(123.0), "snapshot revisit must restore updated s.food_units");
    }

    #[test]
    fn snapshot_revisit_after_tier1_year_advances_ages_and_retires_citizens() {
        let mut city = TwoTierCity::with_population(42, 6_000, 300, 2);
        let q = 7usize;
        let mut expected_ages = Vec::new();
        let mut tracked_retirees = Vec::new();
        {
            let w = city.visit_quarter(q);
            let alive: Vec<_> = w
                .people
                .iter()
                .copied()
                .filter(|&id| w.beings[id as usize].alive && w.is_person(id))
                .collect();
            for &id in &alive {
                if let Some(j) = w.who(id).job {
                    let p = w.who_mut(id);
                    p.age = 64;
                    p.pension = false;
                    tracked_retirees.push((id, j as usize));
                } else {
                    w.who_mut(id).age = 59;
                }
                expected_ages.push((id, w.who(id).age));
            }
            assert!(!tracked_retirees.is_empty());
        }
        city.unvisit_quarter(q);
        for _ in 0..COHORT_YEAR_DAYS {
            city.step_day_background(2);
        }
        let mut aged_59_survivors = 0usize;
        let mut retired_survivors = 0usize;
        {
            let w = city.visit_quarter(q);
            for &(id, age0) in &expected_ages {
                if (id as usize) < w.beings.len()
                    && w.beings[id as usize].alive
                    && w.is_person(id)
                {
                    assert_eq!(w.who(id).age, age0 + 1);
                    if age0 == 59 {
                        aged_59_survivors += 1;
                    }
                }
            }
            for &(id, job_idx) in &tracked_retirees {
                if (id as usize) < w.beings.len()
                    && w.beings[id as usize].alive
                    && w.is_person(id)
                {
                    assert!(w.who(id).pension);
                    assert_eq!(w.who(id).job, None);
                    assert_eq!(w.jobs[job_idx].holder, None);
                    retired_survivors += 1;
                }
            }
        }
        assert!(aged_59_survivors > 0);
        assert!(retired_survivors > 0);
        city.unvisit_quarter(q);
        let summary = city.summary(q);
        assert!(
            summary.age_buckets[4] >= (aged_59_survivors + retired_survivors) as u32,
            "summary buckets reverted to stale ages: {:?}",
            summary.age_buckets
        );
    }

    #[test]
    fn visit_quarter_midday_revisit_rebases_trips_since_until_and_settled_jobs() {
        let mut city = TwoTierCity::new(73, 8, 200, 0);
        let q = 3usize;
        let (phase, settled_before, trips_before) = {
            let w = city.visit_quarter(q);
            w.advance(14 * HOUR + 5 * 60);
            for _ in 0..360 {
                let trips = w
                    .beings
                    .iter()
                    .filter(|b| b.alive && b.trip.is_some())
                    .count();
                let settled = w.jobs.iter().filter(|j| j.settled > 0).count();
                if trips >= 2 && settled > 0 && w.now % DAY > 0 {
                    break;
                }
                w.advance(60);
            }
            let settled = w.jobs.iter().filter(|j| j.settled > 0).count();
            let trips = w
                .beings
                .iter()
                .filter(|b| b.alive && b.trip.is_some())
                .count();
            (w.now % DAY, settled, trips)
        };
        assert!(phase > 0, "expected non-zero mid-day phase");
        assert!(settled_before > 0, "expected settled jobs after 14:00");
        assert!(trips_before >= 2, "expected active trips mid-day");

        city.unvisit_quarter(q);
        for _ in 0..10 {
            city.step_day_background(2);
        }

        let w = city.visit_quarter(q);
        assert_eq!(w.now % DAY, phase, "circadian phase must be preserved");
        assert_eq!(w.now / DAY, 10, "day must match background elapsed days");
        let cur_day = w.now / DAY;
        for b in &w.beings {
            if !b.alive {
                continue;
            }
            assert!(b.since <= w.now, "b.since {} > w.now {}", b.since, w.now);
            assert!(b.felt <= w.now, "b.felt {} > w.now {}", b.felt, w.now);
            assert!(
                w.now.saturating_sub(b.felt) <= DAY,
                "b.felt {} lagged >1 day behind {}",
                b.felt,
                w.now
            );
            if let Some(trip) = &b.trip {
                assert!(trip.left <= w.now, "trip.left {} > w.now {}", trip.left, w.now);
                assert!(
                    trip.arrive >= w.now,
                    "trip.arrive {} < w.now {}",
                    trip.arrive,
                    w.now
                );
            }
        }
        for j in &w.jobs {
            if j.settled > 0 || j.holder.is_some() {
                assert!(
                    j.settled >= cur_day - 1,
                    "job settled day {} lagged behind cur_day {}",
                    j.settled,
                    cur_day
                );
            }
        }
        let mut prev_when = 0u32;
        for ev in w.book.events.iter() {
            assert!(
                ev.when >= prev_when,
                "chronicle timestamp {} regressed below {}",
                ev.when,
                prev_when
            );
            prev_when = ev.when;
        }
        assert!(city.conservation_invariants().is_exact());
    }

    #[test]
    fn bulk_set_world_living_conserves_money_and_clears_references() {
        let mut city = TwoTierCity::new(19, 2, 180, 1);
        let money_before = {
            let w = city.visit_quarter(0);
            w.advance(14 * HOUR);
            let money = w.all_money();
            let before = w.people.len();
            assert!(before > 60);
            set_world_living(w, 25);
            assert_eq!(w.people.len(), 25);
            assert_eq!(w.all_money(), money);
            for j in &w.jobs {
                if let Some(h) = j.holder {
                    assert!(w.beings[h as usize].alive, "dead job holder {h}");
                }
            }
            for f in &w.firms {
                if let Some(boss) = f.boss {
                    assert!(w.beings[boss as usize].alive, "dead firm boss {boss}");
                }
            }
            for &id in &w.people {
                assert!(w.beings[id as usize].alive);
                if let Some(partner) = w.partner(id) {
                    assert!(w.beings[partner as usize].alive, "dead partner {partner}");
                }
            }
            for place in &w.land.places {
                for &o in &place.here {
                    assert!(w.beings[o as usize].alive, "dead occupant {o} in place.here");
                }
            }
            for &t in &w.travelling {
                assert!(w.beings[t as usize].alive, "dead traveller {t}");
            }
            money
        };
        assert_eq!(city.visit_quarter(0).all_money(), money_before);
    }

    #[test]
    fn compact_delta_log_handles_snapshot_cursors_and_zero_keep() {
        let mut city = TwoTierCity::new(55, 8, 120, 0);
        // Quarter 1 snapshotted at tip (no post-snapshot deltas).
        // Quarter 2 snapshotted mid-chain (cursor retained after compaction).
        // Quarter 3 snapshotted early (cursor dropped after compaction -> remaps to NO_DELTA).
        for _ in 0..5 {
            city.step_day_background(1);
        }
        {
            let _ = city.visit_quarter(3);
        }
        city.unvisit_quarter(3);

        for _ in 0..15 {
            city.step_day_background(1);
            city.migrate(3, 4, 1, 1_000);
        }
        {
            let _ = city.visit_quarter(2);
        }
        city.unvisit_quarter(2);
        city.migrate(2, 5, 1, 1_000);
        city.migrate(2, 5, 1, 1_000);
        {
            let _ = city.visit_quarter(1);
        }
        city.unvisit_quarter(1);

        let before_q1_pending = city
            .quarter_deltas_since(1, city.snapshots[&1].delta_head)
            .len();
        let before_q2_pending = city
            .quarter_deltas_since(2, city.snapshots[&2].delta_head)
            .len();
        assert_eq!(before_q1_pending, 0);
        assert_eq!(before_q2_pending, 2);

        let dropped = city.compact_delta_log(4);
        assert!(dropped > 0);
        assert!(city.delta_log_len() <= city.len() * 4);
        assert_eq!(city.delta_log.len(), city.delta_prev.len());

        // Second compaction with the same bound drops 0 entries.
        assert_eq!(city.compact_delta_log(4), 0);

        // Snapshot cursors remain exact and non-dangling.
        assert_eq!(
            city.quarter_deltas_since(1, city.snapshots[&1].delta_head)
                .len(),
            0
        );
        assert_eq!(
            city.quarter_deltas_since(2, city.snapshots[&2].delta_head)
                .len(),
            2
        );
        assert_eq!(city.snapshots[&3].delta_head, NO_DELTA);
        assert_eq!(
            city.quarter_deltas_since(3, city.snapshots[&3].delta_head)
                .len(),
            4
        );

        // Revisiting all three snapshotted quarters succeeds cleanly with exact conservation.
        for q in [1usize, 2, 3] {
            let _ = city.visit_quarter(q);
            city.unvisit_quarter(q);
        }
        assert!(city.conservation_invariants().is_exact());

        // Zero-keep compaction clears everything cleanly.
        let cleared = city.compact_delta_log(0);
        assert!(cleared > 0);
        assert_eq!(city.delta_log_len(), 0);
        for q in 0..city.len() {
            assert_eq!(city.summary(q).delta_log_head, NO_DELTA);
        }
        for snap in city.snapshots.values() {
            assert_eq!(snap.delta_head, NO_DELTA);
        }
        assert!(city.conservation_invariants().is_exact());
    }
}
