// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Honest A/B probe for M5 (`Dual-Rate Speculative Motion Matching`).
//!
//! Benchmarks 256 walkers over 300 frames at 60 Hz (`search_every = 6` ticks = 100 ms)
//! against the real `own::database(&Style::default())` indexed via `QuantizedSoaIndex`:
//! - `SyncBurst`: classic burst where all 256 walkers search on `t % 6 == 0`.
//! - `StaggeredBatch`: deterministic phase-slot batching (`ceil(256 / 6)` slice/tick)
//!   with drift-invalidated speculative caching on off-slot ticks.
//!
//! Run with:
//! `cargo run -p foreplay-motion --release --example probe_m5_spec_match`

use core::hint::black_box;
use foreplay_motion::database::{DIMS, Database, MIN_RUNWAY};
use foreplay_motion::flow_engine::index::{FeatureIndex, SearchHit, SearchQuery};
use foreplay_motion::flow_engine::kdtree::QuantizedSoaIndex;
use foreplay_motion::flow_engine::spec_match::{ScheduleMode, SpeculativeScheduler};
use foreplay_motion::own::{self, Style};
use std::time::Instant;

const WALKERS: usize = 256;
const WARMUP_FRAMES: usize = 30;
const BENCH_FRAMES: usize = 300;
const SEARCH_EVERY: usize = 6; // 100 ms @ 60 Hz
const TURN_PROB: f32 = 0.015; // occasional sharp turn per walker per tick
const KILL_MIN_JITTER_REDUCTION: f64 = 1.5;

const EMPTY_HIT: SearchHit = SearchHit {
    frame: 0,
    cost: f32::INFINITY,
    visited_blocks: 0,
};

struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn next_unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn next_signed(&mut self) -> f32 {
        self.next_unit() * 2.0 - 1.0
    }
}

struct ClipRange {
    start: usize,
    searchable_len: usize,
}

struct FrameStats {
    min_us: f64,
    p50_us: f64,
    p95_us: f64,
    p99_us: f64,
    max_us: f64,
    mean_us: f64,
}

fn dist_sq(a: &[f32; DIMS], b: &[f32; DIMS]) -> f32 {
    let mut sum = 0.0f32;
    for d in 0..DIMS {
        let diff = a[d] - b[d];
        sum += diff * diff;
    }
    sum
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn summarize(samples_us: &mut [f64]) -> FrameStats {
    samples_us.sort_by(f64::total_cmp);
    let mean_us = if samples_us.is_empty() {
        0.0
    } else {
        samples_us.iter().sum::<f64>() / (samples_us.len() as f64)
    };
    FrameStats {
        min_us: samples_us.first().copied().unwrap_or(0.0),
        p50_us: percentile(samples_us, 0.50),
        p95_us: percentile(samples_us, 0.95),
        p99_us: percentile(samples_us, 0.99),
        max_us: samples_us.last().copied().unwrap_or(0.0),
        mean_us,
    }
}

fn build_clip_ranges(db: &Database) -> Vec<ClipRange> {
    let mut ranges = Vec::with_capacity(db.clip_start.len());
    for c in 0..db.clip_start.len() {
        let start = db.clip_start[c];
        let end = db.clip_start.get(c + 1).copied().unwrap_or(db.frames.len());
        let searchable_len = db.frames[start..end]
            .iter()
            .take_while(|f| f.runway >= MIN_RUNWAY)
            .count();
        if searchable_len >= 2 {
            ranges.push(ClipRange {
                start,
                searchable_len,
            });
        }
    }
    ranges
}

/// Generates realistic 60 Hz walker query streams (smooth 30 fps clip interpolation +
/// occasional sharp turns) and returns `(frames, calibrated_drift_thresh_sq, sharp_turns)`.
fn generate_workload(db: &Database, ranges: &[ClipRange]) -> (Vec<Vec<SearchQuery>>, f32, u64) {
    let total_frames = WARMUP_FRAMES + BENCH_FRAMES;
    let mut rng = Lcg(0x5EED_C0DE_2026_0005);

    struct WalkerState {
        clip: usize,
        pos: f32,
        bias: [f32; DIMS],
    }

    let mut walkers: Vec<WalkerState> = (0..WALKERS)
        .map(|w| {
            let clip = (w * 7 + (rng.next_u64() as usize)) % ranges.len();
            let len = ranges[clip].searchable_len;
            let pos = rng.next_unit() * ((len - 1) as f32);
            let bias = core::array::from_fn(|_| rng.next_signed() * 0.04);
            WalkerState { clip, pos, bias }
        })
        .collect();

    let mut frames: Vec<Vec<SearchQuery>> = Vec::with_capacity(total_frames);
    let mut sharp_turns = 0u64;
    let mut smooth_5tick_sq = Vec::new();
    let mut last_turn_frame = vec![usize::MAX; WALKERS];

    for t in 0..total_frames {
        let mut tick_queries = Vec::with_capacity(WALKERS);
        for w in 0..WALKERS {
            let st = &mut walkers[w];
            let mut turned = false;

            if rng.next_unit() < TURN_PROB {
                // Sharp turn / sudden gait change to a different clip & phase.
                st.clip = (st.clip + 1 + (rng.next_u64() as usize) % (ranges.len() - 1).max(1))
                    % ranges.len();
                let len = ranges[st.clip].searchable_len;
                st.pos = rng.next_unit() * ((len - 1) as f32);
                for b in &mut st.bias {
                    *b = rng.next_signed() * 0.06;
                }
                if t >= WARMUP_FRAMES {
                    sharp_turns += 1;
                }
                last_turn_frame[w] = t;
                turned = true;
            } else {
                // Smooth 60 Hz advance through a 30 fps clip (+0.5 frames/tick).
                let len = ranges[st.clip].searchable_len;
                st.pos += 0.5;
                if st.pos >= (len - 1) as f32 {
                    st.pos = 0.0;
                }
            }

            let range = &ranges[st.clip];
            let idx0 = (st.pos as usize).min(range.searchable_len - 1);
            let idx1 = (idx0 + 1) % range.searchable_len;
            let alpha = st.pos.fract();
            let f0 = &db.features[range.start + idx0];
            let f1 = &db.features[range.start + idx1];
            let features = core::array::from_fn(|d| {
                f0[d] + (f1[d] - f0[d]) * alpha + st.bias[d]
            });

            if !turned
                && t >= SEARCH_EVERY
                && (last_turn_frame[w] == usize::MAX || t - last_turn_frame[w] >= SEARCH_EVERY)
            {
                let prev = &frames[t - (SEARCH_EVERY - 1)][w].features;
                smooth_5tick_sq.push(dist_sq(prev, &features));
            }

            tick_queries.push(SearchQuery {
                features,
                allowed_groups: u64::MAX,
                allow_sideways: true,
                max_cost: f32::INFINITY,
            });
        }
        frames.push(tick_queries);
    }

    smooth_5tick_sq.sort_by(f32::total_cmp);
    let p95_smooth = if smooth_5tick_sq.is_empty() {
        1.0
    } else {
        let idx = ((smooth_5tick_sq.len() - 1) as f64 * 0.95).round() as usize;
        smooth_5tick_sq[idx.min(smooth_5tick_sq.len() - 1)]
    };
    let drift_thresh_sq = (p95_smooth * 1.25).max(1.0);

    (frames, drift_thresh_sq, sharp_turns)
}

fn run_mode(
    idx: &QuantizedSoaIndex,
    frames: &[Vec<SearchQuery>],
    mode: ScheduleMode,
    drift_thresh_sq: f32,
) -> (FrameStats, foreplay_motion::flow_engine::spec_match::SchedulerStats, usize) {
    let mut sched = SpeculativeScheduler::new(WALKERS, SEARCH_EVERY, mode)
        .with_drift_thresh_sq(drift_thresh_sq)
        .with_speculative_cache(true);
    let mut hits = vec![EMPTY_HIT; WALKERS];

    for frame_queries in frames.iter().take(WARMUP_FRAMES) {
        let executed = sched.step_frame(
            idx,
            black_box(frame_queries.as_slice()),
            black_box(hits.as_mut_slice()),
        );
        black_box((executed, hits[0].frame, hits[WALKERS - 1].cost));
    }

    sched.reset_stats();
    let mut samples_us = Vec::with_capacity(BENCH_FRAMES);
    let mut checksum = 0usize;

    for frame_queries in frames.iter().skip(WARMUP_FRAMES).take(BENCH_FRAMES) {
        let t0 = Instant::now();
        let executed = sched.step_frame(
            idx,
            black_box(frame_queries.as_slice()),
            black_box(hits.as_mut_slice()),
        );
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
        samples_us.push(elapsed_us);
        checksum = checksum
            .wrapping_add(executed)
            .wrapping_add(hits[executed % WALKERS].frame);
    }

    let stats = sched.stats();
    (summarize(&mut samples_us), stats, black_box(checksum))
}

fn main() {
    let db = own::database(&Style::default());
    let ranges = build_clip_ranges(&db);
    if ranges.is_empty() {
        eprintln!("probe_m5_spec_match: database contains no searchable clips with len >= 2");
        return;
    }

    let idx = QuantizedSoaIndex::from_database(&db, |clip| 1u64 << (clip % 64));
    let (frames, drift_thresh_sq, sharp_turns) = generate_workload(&db, &ranges);

    let (sync_time, sync_stats, sync_sum) =
        run_mode(&idx, &frames, ScheduleMode::SyncBurst, drift_thresh_sq);
    let (stag_time, stag_stats, stag_sum) =
        run_mode(&idx, &frames, ScheduleMode::StaggeredBatch, drift_thresh_sq);

    let jitter_reduction = if stag_time.p99_us > 0.0 {
        sync_time.p99_us / stag_time.p99_us
    } else {
        f64::INFINITY
    };

    let off_slot_checks = stag_stats.cache_hits + stag_stats.drift_invalidations + stag_stats.filter_invalidations;
    let drift_invalidation_rate = if off_slot_checks > 0 {
        (stag_stats.drift_invalidations as f64) / (off_slot_checks as f64) * 100.0
    } else {
        0.0
    };
    let verdict = if jitter_reduction >= KILL_MIN_JITTER_REDUCTION {
        "PASS"
    } else {
        "FAIL"
    };

    println!("=== M5 Probe: Dual-Rate Speculative Motion Matching ===");
    println!(
        "Corpus: {} frames ({} clips), indexed={} valid | Working set: {:.1} KiB exact",
        db.frames.len(),
        db.names.len(),
        idx.len(),
        (idx.exact_working_set_bytes() as f64) / 1024.0
    );
    println!(
        "Workload: {} walkers x {} frames (warmup {}) | period={} @ 60 Hz (100 ms) | sharp_turns={} | drift_thresh_sq={:.3}",
        WALKERS, BENCH_FRAMES, WARMUP_FRAMES, SEARCH_EVERY, sharp_turns, drift_thresh_sq
    );
    println!(
        "SyncBurst      us: min={:.1} p50={:.1} p95={:.1} p99={:.1} max={:.1} mean={:.1} | searches={} cache_hits={} (sum={})",
        sync_time.min_us,
        sync_time.p50_us,
        sync_time.p95_us,
        sync_time.p99_us,
        sync_time.max_us,
        sync_time.mean_us,
        sync_stats.searches,
        sync_stats.cache_hits,
        sync_sum
    );
    println!(
        "StaggeredBatch us: min={:.1} p50={:.1} p95={:.1} p99={:.1} max={:.1} mean={:.1} | searches={} cache_hits={} drift_inv={} ({:.2}%) (sum={})",
        stag_time.min_us,
        stag_time.p50_us,
        stag_time.p95_us,
        stag_time.p99_us,
        stag_time.max_us,
        stag_time.mean_us,
        stag_stats.searches,
        stag_stats.cache_hits,
        stag_stats.drift_invalidations,
        drift_invalidation_rate,
        stag_sum
    );
    println!("p99 jitter reduction factor (sync_p99 / staggered_p99): {:.2}x", jitter_reduction);
    println!(
        "KILL CRITERION (jitter_reduction >= {:.1}x): {}",
        KILL_MIN_JITTER_REDUCTION, verdict
    );
}
