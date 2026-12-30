// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! M3 probe: `256-Clip [u64; 4] Exact Slab Pruning` (`Slab256Index`).
//!
//! Benchmarks `N = 50,000` clustered multi-style frames across `256` clips:
//! - Verifies `0` false negatives across 100 random queries vs exact `f32` brute force
//!   (both full 256-clip mask and sparse 8-clip mask).
//! - Measures `min / p50 / p99` latency in `µs` with warmup and `black_box`.
//! - Reports exact memory footprint (`hot_bytes`, `exact_slab_bytes`, `bytes`) vs raw `f32` AoS.
//! - Prints explicit KILL CRITERION verdict (`PASS` iff `false_negatives == 0 && p99_us <= 20.0`,
//!   target `< 8.0 µs`).

use core::hint::black_box;
use foreplay_motion::database::DIMS;
use foreplay_motion::flow_engine::slab_256::{Mask256, Slab256Index};
use std::time::Instant;

const N_FRAMES: usize = 50_000;
const N_CLIPS: usize = 256;
const N_VERIFY_QUERIES: usize = 100;
const N_BENCH_QUERIES: usize = 2_000;
const WARMUP_QUERIES: usize = 200;
const KILL_P99_US: f64 = 20.0;
const TARGET_P99_US: f64 = 8.0;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + (hi - lo) * u
    }

    fn normal_approx(&mut self) -> f32 {
        // Bates-3 approximation to unit-variance Gaussian.
        self.uniform(-1.0, 1.0) + self.uniform(-1.0, 1.0) + self.uniform(-1.0, 1.0)
    }
}

fn generate_dataset() -> (Vec<[f32; DIMS]>, Vec<u16>, Vec<bool>, Vec<bool>) {
    let mut rng = SplitMix64(0x51AB_2560_F04E_91A7);

    // 16 style clusters (locomotion, strafe, sprint, crouch, combat, sport, idle, turn...).
    let mut centers = [[0.0f32; DIMS]; 16];
    for c in &mut centers {
        for v in c.iter_mut() {
            *v = rng.normal_approx() * 1.4;
        }
    }

    let mut features = Vec::with_capacity(N_FRAMES);
    let mut clip_ids = Vec::with_capacity(N_FRAMES);
    let mut sideways = Vec::with_capacity(N_FRAMES);
    let mut runway_ok = Vec::with_capacity(N_FRAMES);

    let frames_per_clip = N_FRAMES / N_CLIPS;
    for i in 0..N_FRAMES {
        let clip = (i / frames_per_clip).min(N_CLIPS - 1);
        let local_t = (i % frames_per_clip) as f32;
        let cluster = &centers[clip % centers.len()];
        let is_strafe = (clip % 8) == 3;
        let phase = local_t * 0.14 + (clip as f32) * 0.37;

        let mut row = [0.0f32; DIMS];
        for (d, val) in row.iter_mut().enumerate() {
            let osc = ((phase * (1.0 + (d % 5) as f32 * 0.25) + d as f32 * 0.7).sin()) * 0.85;
            let clip_offset = (((clip as f32) * 0.19 + d as f32 * 1.13).cos()) * 0.45;
            *val = cluster[d] + osc + clip_offset + rng.normal_approx() * 0.12;
        }

        features.push(row);
        clip_ids.push(clip as u16);
        sideways.push(is_strafe);
        runway_ok.push(true);
    }

    (features, clip_ids, sideways, runway_ok)
}

#[inline]
fn dist2_f32(a: &[f32; DIMS], b: &[f32; DIMS]) -> f32 {
    let mut s = 0.0f32;
    for d in 0..DIMS {
        let diff = a[d] - b[d];
        s += diff * diff;
    }
    s
}

fn brute_force(
    features: &[[f32; DIMS]],
    clip_ids: &[u16],
    sideways: &[bool],
    q: &[f32; DIMS],
    allowed: &Mask256,
    allow_sideways: bool,
) -> Option<(usize, f32)> {
    let mut best = None::<(usize, f32)>;
    for i in 0..features.len() {
        if !allow_sideways && sideways[i] {
            continue;
        }
        if !allowed.contains_clip(clip_ids[i] as usize) {
            continue;
        }
        let d2 = dist2_f32(&features[i], q);
        match best {
            None => best = Some((i, d2)),
            Some((bi, bd)) if d2 < bd || (d2 == bd && i < bi) => best = Some((i, d2)),
            _ => {}
        }
    }
    best
}

fn percentiles_us(samples: &mut [f64]) -> (f64, f64, f64) {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let n = samples.len();
    let min = samples[0];
    let p50 = samples[n / 2];
    let p99 = samples[(n * 99) / 100];
    (min, p50, p99)
}

fn main() {
    let (features, clip_ids, sideways, runway_ok) = generate_dataset();
    let t_build = Instant::now();
    let index = Slab256Index::build(&features, &clip_ids, &sideways, &runway_ok);
    let build_ms = t_build.elapsed().as_secs_f64() * 1_000.0;

    let mut rng = SplitMix64(0x9999_AAAA_BBBB_CCCC);
    let mut queries = Vec::with_capacity(N_BENCH_QUERIES);
    for i in 0..N_BENCH_QUERIES {
        let anchor = &features[(i * 97 + 13) % features.len()];
        let mut q = [0.0f32; DIMS];
        for d in 0..DIMS {
            q[d] = anchor[d] + rng.normal_approx() * 0.35;
        }
        queries.push(q);
    }

    // Sparse 8-clip mask spanning all 4 u64 words (boundary-crossing clip IDs).
    let mut sparse_mask = Mask256::EMPTY;
    for c in [0usize, 63, 64, 127, 128, 191, 224, 255] {
        sparse_mask.set_clip(c);
    }
    let full_mask = Mask256::ALL;

    // 1. Exactness verification against brute-force f32 (100 random queries × full & sparse).
    let mut false_negatives = 0usize;
    for (qi, q) in queries.iter().take(N_VERIFY_QUERIES).enumerate() {
        let allow_sideways = (qi % 2) == 0;
        for (label, mask) in [("full-256", &full_mask), ("sparse-8", &sparse_mask)] {
            let got = index.search_exact(q, mask, allow_sideways);
            let exp = brute_force(&features, &clip_ids, &sideways, q, mask, allow_sideways);
            if got != exp {
                false_negatives += 1;
                eprintln!(
                    "MISMATCH q={qi} mask={label} allow_sideways={allow_sideways}: got={got:?} exp={exp:?}"
                );
            }
        }
    }

    // 2. Warmup.
    for q in queries.iter().take(WARMUP_QUERIES) {
        black_box(index.search_exact(black_box(q), &full_mask, true));
        black_box(index.search_exact(black_box(q), &sparse_mask, true));
    }

    // 3. Benchmark Slab256Index::search_exact (full 256-clip mask).
    let mut full_us = Vec::with_capacity(N_BENCH_QUERIES);
    for q in &queries {
        let t0 = Instant::now();
        let hit = index.search_exact(black_box(q), &full_mask, true);
        let dt = t0.elapsed().as_secs_f64() * 1_000_000.0;
        black_box(hit);
        full_us.push(dt);
    }
    let (full_min, full_p50, full_p99) = percentiles_us(&mut full_us);

    // 4. Benchmark Slab256Index::search_exact (sparse 8-clip mask).
    let mut sparse_us = Vec::with_capacity(N_BENCH_QUERIES);
    for q in &queries {
        let t0 = Instant::now();
        let hit = index.search_exact(black_box(q), &sparse_mask, true);
        let dt = t0.elapsed().as_secs_f64() * 1_000_000.0;
        black_box(hit);
        sparse_us.push(dt);
    }
    let (sparse_min, sparse_p50, sparse_p99) = percentiles_us(&mut sparse_us);

    // 5. Benchmark brute-force f32 (full mask, 100 queries).
    let mut bf_us = Vec::with_capacity(N_VERIFY_QUERIES);
    for q in queries.iter().take(N_VERIFY_QUERIES) {
        let t0 = Instant::now();
        let hit = brute_force(&features, &clip_ids, &sideways, black_box(q), &full_mask, true);
        let dt = t0.elapsed().as_secs_f64() * 1_000_000.0;
        black_box(hit);
        bf_us.push(dt);
    }
    let (bf_min, bf_p50, bf_p99) = percentiles_us(&mut bf_us);

    let raw_bytes = index.raw_aos_bytes();
    let hot_bytes = index.hot_bytes();
    let cold_bytes = index.exact_slab_bytes();
    let total_bytes = index.bytes();
    let hot_ratio = (hot_bytes as f64) / (raw_bytes as f64);
    let speedup_full = bf_p50 / full_p50;
    let speedup_sparse = bf_p50 / sparse_p50;

    println!("=== M3 Probe: Slab256Index (256-Clip [u64; 4] Exact Slab Pruning) ===");
    println!(
        "dataset: N={} frames, {} clips, DIMS={}, uniform_i32={}, nodes={}, blocks={}, build={:.2} ms",
        index.len(),
        N_CLIPS,
        DIMS,
        index.uses_uniform_i32(),
        index.node_count(),
        index.block_count(),
        build_ms
    );
    println!(
        "memory: raw_f32_aos={} B ({:.2} MiB) | hot_q16={} B ({:.2} MiB, {:.1}% of raw) | cold_exact={} B ({:.2} MiB) | total={} B ({:.2} MiB)",
        raw_bytes,
        raw_bytes as f64 / (1024.0 * 1024.0),
        hot_bytes,
        hot_bytes as f64 / (1024.0 * 1024.0),
        hot_ratio * 100.0,
        cold_bytes,
        cold_bytes as f64 / (1024.0 * 1024.0),
        total_bytes,
        total_bytes as f64 / (1024.0 * 1024.0),
    );
    println!(
        "exactness: verify_queries={} (x2 masks = {}), false_negatives={}",
        N_VERIFY_QUERIES,
        N_VERIFY_QUERIES * 2,
        false_negatives
    );
    println!(
        "latency (µs) brute_force_f32 (full): min={:.2}  p50={:.2}  p99={:.2}",
        bf_min, bf_p50, bf_p99
    );
    println!(
        "latency (µs) slab256 (full-256):     min={:.2}  p50={:.2}  p99={:.2}  ({:.1}x vs BF p50)",
        full_min, full_p50, full_p99, speedup_full
    );
    println!(
        "latency (µs) slab256 (sparse-8):     min={:.2}  p50={:.2}  p99={:.2}  ({:.1}x vs BF p50)",
        sparse_min, sparse_p50, sparse_p99, speedup_sparse
    );

    let worst_p99 = full_p99.max(sparse_p99);
    let pass = false_negatives == 0 && worst_p99 <= KILL_P99_US;
    let target_hit = false_negatives == 0 && worst_p99 <= TARGET_P99_US;
    println!(
        "KILL CRITERION (false_negatives == 0 && p99_us <= {:.1}, target < {:.1}): {} (worst_p99={:.2} µs, target_hit={})",
        KILL_P99_US,
        TARGET_P99_US,
        if pass { "PASS" } else { "FAIL" },
        worst_p99,
        target_hit
    );

    if !pass {
        std::process::exit(1);
    }
}
