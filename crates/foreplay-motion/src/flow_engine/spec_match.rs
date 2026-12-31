// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Dual-rate speculative motion-matching scheduler.
//!
//! Eliminates frame-time spikes when `N` characters share a periodic motion-matching
//! cadence (e.g., every 3 ticks at 30 Hz or 6 ticks at 60 Hz for a 100 ms search rate):
//! - [`ScheduleMode::SyncBurst`] mirrors the classic burst pattern where all `N` walkers
//!   search on tick `t % period == 0`.
//! - [`ScheduleMode::StaggeredBatch`] assigns each walker a deterministic phase slot
//!   `i % period` so each tick searches only its `ceil(N / period)` slice, optionally
//!   caching speculative `M+1` candidate hits that are immediately invalidated whenever
//!   the query drifts beyond `drift_thresh_sq` or its filter mask changes.
//!
//! Steady-state [`SpeculativeScheduler::step_frame`] performs zero heap allocations.

use crate::database::DIMS;
use crate::flow_engine::index::{FeatureIndex, SearchHit, SearchQuery};

/// Default search period in ticks (`3` ticks = 100 ms at 30 Hz; use `6` at 60 Hz).
pub const DEFAULT_PERIOD: usize = 3;

/// Default squared feature-space drift threshold triggering immediate cache invalidation.
pub const DEFAULT_DRIFT_THRESH_SQ: f32 = 1.0;

/// Sentinel hit stored before a slot is populated (never served as valid).
const EMPTY_HIT: SearchHit = SearchHit {
    frame: 0,
    cost: f32::INFINITY,
    visited_blocks: 0,
};

/// Scheduling strategy for batched motion-matching queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleMode {
    /// Classic burst: all walkers search together when `tick % period == 0`.
    SyncBurst,
    /// Staggered phase-slot batching with optional drift-invalidated speculative caching.
    StaggeredBatch,
}

/// Cumulative scheduling telemetry collected across [`SpeculativeScheduler::step_frame`] calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchedulerStats {
    /// Exact count of `FeatureIndex::search` calls executed.
    pub searches: u64,
    /// Off-slot walker ticks satisfied directly from a valid cached hit.
    pub cache_hits: u64,
    /// Off-slot cached hits invalidated because query drift exceeded `drift_thresh_sq`.
    pub drift_invalidations: u64,
    /// Off-slot cached hits invalidated because query filters changed.
    pub filter_invalidations: u64,
}

/// Per-walker cached query and hit state for zero-allocation steady-state stepping.
#[derive(Clone, Copy, Debug)]
struct WalkerCache {
    query: [f32; DIMS],
    hit: SearchHit,
    allowed_groups: u64,
    allow_sideways: bool,
    max_cost: f32,
    last_refresh_tick: u64,
    valid: bool,
}

impl WalkerCache {
    const fn empty() -> Self {
        Self {
            query: [0.0; DIMS],
            hit: EMPTY_HIT,
            allowed_groups: 0,
            allow_sideways: false,
            max_cost: f32::INFINITY,
            last_refresh_tick: 0,
            valid: false,
        }
    }
}

/// Deterministic dual-rate scheduler for `N` motion-matching walkers.
#[derive(Clone, Debug)]
pub struct SpeculativeScheduler {
    mode: ScheduleMode,
    period: usize,
    tick: u64,
    drift_thresh_sq: f32,
    speculative_cache: bool,
    slots: Vec<WalkerCache>,
    stats: SchedulerStats,
}

impl SpeculativeScheduler {
    /// Creates a scheduler managing `walker_count` walkers on a `period`-tick cadence.
    ///
    /// A `period` of `0` is safely clamped to `1` (every walker searches every tick).
    /// Speculative drift-checked caching is enabled by default with
    /// [`DEFAULT_DRIFT_THRESH_SQ`].
    pub fn new(walker_count: usize, period: usize, mode: ScheduleMode) -> Self {
        Self {
            mode,
            period: period.max(1),
            tick: 0,
            drift_thresh_sq: DEFAULT_DRIFT_THRESH_SQ,
            speculative_cache: true,
            slots: vec![WalkerCache::empty(); walker_count],
            stats: SchedulerStats::default(),
        }
    }

    /// Configures the squared feature-space drift threshold for speculative cache invalidation.
    ///
    /// Negative or NaN thresholds are clamped to `0.0` (invalidate on any non-zero drift).
    /// Pass `f32::INFINITY` to disable feature-drift invalidation while keeping filter checks.
    #[must_use]
    pub fn with_drift_thresh_sq(mut self, drift_thresh_sq: f32) -> Self {
        self.set_drift_thresh_sq(drift_thresh_sq);
        self
    }

    /// Enables or disables drift-checked speculative `M+1` candidate caching in
    /// [`ScheduleMode::StaggeredBatch`].
    #[must_use]
    pub fn with_speculative_cache(mut self, enabled: bool) -> Self {
        self.speculative_cache = enabled;
        self
    }

    /// Active scheduling mode.
    #[inline]
    pub fn mode(&self) -> ScheduleMode {
        self.mode
    }

    /// Switches scheduling mode without reallocating internal state.
    #[inline]
    pub fn set_mode(&mut self, mode: ScheduleMode) {
        self.mode = mode;
    }

    /// Refresh period in ticks (always `>= 1`).
    #[inline]
    pub fn period(&self) -> usize {
        self.period
    }

    /// Updates the refresh period in ticks (`0` is clamped to `1`).
    #[inline]
    pub fn set_period(&mut self, period: usize) {
        self.period = period.max(1);
    }

    /// Number of walkers pre-allocated in this scheduler.
    #[inline]
    pub fn walker_count(&self) -> usize {
        self.slots.len()
    }

    /// Next tick index that will be executed by [`Self::step_frame`].
    #[inline]
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Squared feature-space drift threshold used for speculative cache invalidation.
    #[inline]
    pub fn drift_thresh_sq(&self) -> f32 {
        self.drift_thresh_sq
    }

    /// Sets the squared feature-space drift threshold (negative/NaN clamped to `0.0`).
    #[inline]
    pub fn set_drift_thresh_sq(&mut self, drift_thresh_sq: f32) {
        self.drift_thresh_sq = if drift_thresh_sq.is_nan() {
            0.0
        } else {
            drift_thresh_sq.max(0.0)
        };
    }

    /// Returns whether drift-checked speculative caching is enabled.
    #[inline]
    pub fn speculative_cache(&self) -> bool {
        self.speculative_cache
    }

    /// Enables or disables drift-checked speculative caching.
    #[inline]
    pub fn set_speculative_cache(&mut self, enabled: bool) {
        self.speculative_cache = enabled;
    }

    /// Deterministic phase slot assigned to `walker`.
    #[inline]
    pub fn phase_slot(&self, walker: usize) -> usize {
        walker % self.period
    }

    /// Tick on which `walker` was last refreshed by `FeatureIndex::search`, if ever.
    #[inline]
    pub fn last_refresh_tick(&self, walker: usize) -> Option<u64> {
        self.slots
            .get(walker)
            .filter(|slot| slot.valid)
            .map(|slot| slot.last_refresh_tick)
    }

    /// Snapshot of cumulative telemetry counters.
    #[inline]
    pub fn stats(&self) -> SchedulerStats {
        self.stats
    }

    /// Zeroes cumulative telemetry counters without clearing cached walker hits.
    #[inline]
    pub fn reset_stats(&mut self) {
        self.stats = SchedulerStats::default();
    }

    /// Resets tick counter, invalidates all cached walker hits, and clears telemetry
    /// without releasing or reallocating memory.
    pub fn reset(&mut self) {
        self.tick = 0;
        for slot in &mut self.slots {
            *slot = WalkerCache::empty();
        }
        self.stats = SchedulerStats::default();
    }

    /// Advances the scheduler by one tick, updating `hits[..n]` where
    /// `n = queries.len().min(hits.len()).min(self.walker_count())`.
    ///
    /// Returns the exact number of `idx.search(...)` calls executed during this tick.
    /// Guaranteed zero heap allocations in steady state.
    pub fn step_frame(
        &mut self,
        idx: &impl FeatureIndex,
        queries: &[SearchQuery],
        hits: &mut [SearchHit],
    ) -> usize {
        let n = queries.len().min(hits.len()).min(self.slots.len());
        if n == 0 {
            self.tick = self.tick.wrapping_add(1);
            return 0;
        }

        let period = self.period;
        let tick = self.tick;
        let active_slot = (tick % (period as u64)) as usize;
        let mode = self.mode;
        let speculative_cache = self.speculative_cache;
        let drift_thresh_sq = self.drift_thresh_sq;

        let mut searches = 0usize;
        let mut cache_hits = 0u64;
        let mut drift_invalidations = 0u64;
        let mut filter_invalidations = 0u64;

        for i in 0..n {
            let q = &queries[i];
            let slot = &mut self.slots[i];

            let filter_changed = !slot.valid
                || slot.allowed_groups != q.allowed_groups
                || slot.allow_sideways != q.allow_sideways
                || !(slot.max_cost == q.max_cost);
            let need_search = match mode {
                ScheduleMode::SyncBurst => {
                    if active_slot == 0 || !slot.valid {
                        true
                    } else if filter_changed {
                        filter_invalidations += 1;
                        true
                    } else {
                        false
                    }
                }
                ScheduleMode::StaggeredBatch => {
                    if !slot.valid || (i % period) == active_slot {
                        true
                    } else if filter_changed {
                        filter_invalidations += 1;
                        true
                    } else if speculative_cache
                        && !(query_dist_sq(&slot.query, &q.features) <= drift_thresh_sq)
                    {
                        drift_invalidations += 1;
                        true
                    } else {
                        false
                    }
                }
            };

            if need_search {
                let hit = idx.search(q);
                slot.query = q.features;
                slot.hit = hit;
                slot.allowed_groups = q.allowed_groups;
                slot.allow_sideways = q.allow_sideways;
                slot.max_cost = q.max_cost;
                slot.last_refresh_tick = tick;
                slot.valid = true;
                hits[i] = hit;
                searches += 1;
            } else {
                hits[i] = slot.hit;
                cache_hits += 1;
            }
        }

        self.stats.searches += searches as u64;
        self.stats.cache_hits += cache_hits;
        self.stats.drift_invalidations += drift_invalidations;
        self.stats.filter_invalidations += filter_invalidations;
        self.tick = tick.wrapping_add(1);
        searches
    }
}

/// 4-way unrolled squared Euclidean distance between two normalized query feature vectors.
#[inline(always)]
fn query_dist_sq(a: &[f32; DIMS], b: &[f32; DIMS]) -> f32 {
    let mut acc = [0.0f32; 4];
    let chunks = DIMS / 4;
    for chunk in 0..chunks {
        let base = chunk * 4;
        for k in 0..4 {
            let diff = a[base + k] - b[base + k];
            acc[k] += diff * diff;
        }
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for d in (chunks * 4)..DIMS {
        let diff = a[d] - b[d];
        sum += diff * diff;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;

    struct CountingIndex {
        points: Vec<[f32; DIMS]>,
        calls: Cell<usize>,
    }

    impl CountingIndex {
        fn new(n: usize) -> Self {
            let points = (0..n)
                .map(|i| {
                    let mut v = [0.0f32; DIMS];
                    v[0] = i as f32;
                    v
                })
                .collect();
            Self {
                points,
                calls: Cell::new(0),
            }
        }
    }

    impl FeatureIndex for CountingIndex {
        fn search(&self, query: &SearchQuery) -> SearchHit {
            self.calls.set(self.calls.get() + 1);
            let mut best_frame = 0usize;
            let mut best_cost = query.max_cost;
            let mut found = false;
            for (idx, p) in self.points.iter().enumerate() {
                let c = query_dist_sq(p, &query.features);
                if c < best_cost {
                    best_cost = c;
                    best_frame = idx;
                    found = true;
                }
            }
            SearchHit {
                frame: best_frame,
                cost: if found { best_cost } else { f32::INFINITY },
                visited_blocks: 1,
            }
        }

        fn len(&self) -> usize {
            self.points.len()
        }
    }

    fn make_query(x: f32) -> SearchQuery {
        let mut features = [0.0f32; DIMS];
        features[0] = x;
        SearchQuery {
            features,
            ..SearchQuery::default()
        }
    }

    #[test]
    fn staggered_refreshes_every_walker_within_period_ticks() {
        let walkers = 10usize;
        let period = 3usize;
        let idx = CountingIndex::new(32);
        let queries: Vec<SearchQuery> = (0..walkers).map(|i| make_query(i as f32)).collect();
        let mut hits = vec![EMPTY_HIT; walkers];

        let mut sched = SpeculativeScheduler::new(walkers, period, ScheduleMode::StaggeredBatch)
            .with_speculative_cache(false);

        // Warm tick 0 fills all uninitialized slots.
        let cold = sched.step_frame(&idx, &queries, &mut hits);
        assert_eq!(cold, walkers);

        let mut counts = Vec::with_capacity(period);
        for _ in 0..period {
            let tick = sched.tick();
            let executed = sched.step_frame(&idx, &queries, &mut hits);
            counts.push(executed);
            assert!(executed <= walkers.div_ceil(period));
            for w in 0..walkers {
                let last = sched.last_refresh_tick(w);
                assert!(last.is_some());
                if let Some(last_tick) = last {
                    assert!(
                        tick - last_tick < period as u64,
                        "walker {w} stale at tick {tick} (last={last_tick}, period={period})"
                    );
                }
            }
        }

        let total_cycle: usize = counts.iter().sum();
        assert_eq!(total_cycle, walkers);
        assert_eq!(counts, vec![3, 3, 4]);
    }

    #[test]
    fn sync_burst_spikes_only_on_period_boundaries() {
        let walkers = 8usize;
        let period = 4usize;
        let idx = CountingIndex::new(16);
        let queries: Vec<SearchQuery> = (0..walkers).map(|i| make_query(i as f32)).collect();
        let mut hits = vec![EMPTY_HIT; walkers];

        let mut sched = SpeculativeScheduler::new(walkers, period, ScheduleMode::SyncBurst);
        let mut executed = Vec::new();
        for _ in 0..8 {
            executed.push(sched.step_frame(&idx, &queries, &mut hits));
        }
        assert_eq!(executed, vec![8, 0, 0, 0, 8, 0, 0, 0]);
        assert_eq!(idx.calls.get(), 16);
        assert_eq!(sched.stats().searches, 16);
        assert_eq!(sched.stats().cache_hits, 48);
    }

    #[test]
    fn drift_thresh_sq_invalidates_stale_cached_hits() {
        let idx = CountingIndex::new(32);
        let mut queries = vec![make_query(2.0), make_query(10.0), make_query(20.0)];
        let mut hits = vec![EMPTY_HIT; 3];

        let mut sched = SpeculativeScheduler::new(3, 6, ScheduleMode::StaggeredBatch)
            .with_drift_thresh_sq(0.25)
            .with_speculative_cache(true);

        // Tick 0: populate all 3 walkers.
        assert_eq!(sched.step_frame(&idx, &queries, &mut hits), 3);
        assert_eq!(hits[0].frame, 2);
        assert_eq!(hits[1].frame, 10);
        assert_eq!(hits[2].frame, 20);

        // Tick 1 (active_slot = 1): walker 1 is scheduled; walker 0 drifts slightly (0.04 <= 0.25)
        // so stays cached; walker 2 drifts sharply (9.0 > 0.25) so MUST invalidate and re-search.
        queries[0] = make_query(2.2);
        queries[2] = make_query(23.0);
        let exec = sched.step_frame(&idx, &queries, &mut hits);
        assert_eq!(exec, 2);
        assert_eq!(hits[0].frame, 2);
        assert_eq!(hits[2].frame, 23);
        assert_eq!(sched.stats().drift_invalidations, 1);
        assert_eq!(sched.stats().cache_hits, 1);

        // Tick 2 (active_slot = 2): filter change on walker 0 must also invalidate.
        queries[0].allow_sideways = false;
        let exec2 = sched.step_frame(&idx, &queries, &mut hits);
        assert_eq!(exec2, 2);
        assert_eq!(sched.stats().filter_invalidations, 1);
    }

    #[test]
    fn period_zero_clamps_to_one_and_handles_empty_slices() {
        let idx = CountingIndex::new(8);
        let mut sched = SpeculativeScheduler::new(4, 0, ScheduleMode::StaggeredBatch);
        assert_eq!(sched.period(), 1);

        // Empty slices never panic or search.
        let mut empty_hits: [SearchHit; 0] = [];
        assert_eq!(sched.step_frame(&idx, &[], &mut empty_hits), 0);
        assert_eq!(idx.calls.get(), 0);

        // Mismatched / truncated slice lengths process only the overlap.
        let queries = vec![make_query(1.0), make_query(3.0)];
        let mut hits = vec![EMPTY_HIT; 1];
        assert_eq!(sched.step_frame(&idx, &queries, &mut hits), 1);
        assert_eq!(hits[0].frame, 1);

        // With clamped period == 1, every tick searches all active walkers.
        let mut full_hits = vec![EMPTY_HIT; 2];
        assert_eq!(sched.step_frame(&idx, &queries, &mut full_hits), 2);
        assert_eq!(sched.step_frame(&idx, &queries, &mut full_hits), 2);
        assert_eq!(full_hits[0].frame, 1);
        assert_eq!(full_hits[1].frame, 3);

        // Reset preserves walker count and clears telemetry cleanly.
        sched.reset();
        assert_eq!(sched.tick(), 0);
        assert_eq!(sched.walker_count(), 4);
        assert_eq!(sched.stats(), SchedulerStats::default());
        assert_eq!(sched.last_refresh_tick(0), None);
    }

    #[test]
    fn zero_walker_scheduler_and_nan_drift_threshold_are_safe() {
        let idx = CountingIndex::new(4);
        let mut zero = SpeculativeScheduler::new(0, 3, ScheduleMode::SyncBurst);
        let q = [make_query(1.0)];
        let mut h = [EMPTY_HIT];
        assert_eq!(zero.step_frame(&idx, &q, &mut h), 0);
        assert_eq!(idx.calls.get(), 0);

        let sched = SpeculativeScheduler::new(2, 3, ScheduleMode::StaggeredBatch)
            .with_drift_thresh_sq(f32::NAN);
        assert_eq!(sched.drift_thresh_sq(), 0.0);
    }
}
