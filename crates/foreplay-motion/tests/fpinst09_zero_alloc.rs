// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-allocation `#[global_allocator]` gate and Apple M5 `--release`
//! benchmark for `FPINST09` / `FPINST9H` (`GRU2×512`+FiLM).

use foreplay_motion::flow_engine::{
    CausalFeatureState, FPINST04_AUX_OUT, FPINST04_POSE_OUT, FPINST09_MAGIC, FPINST09_VERSION,
    FLAG_IS_GRU, FpinstGruModel, KIN_BASE_DIM, StyleVector,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

struct CountingAlloc;

thread_local! {
    static IN_MEASURE: Cell<bool> = const { Cell::new(false) };
    static IN_HOOK: Cell<bool> = const { Cell::new(false) };
    static TL_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static TL_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = IN_HOOK.try_with(|in_hook| {
            if !in_hook.replace(true) {
                let active = IN_MEASURE.try_with(Cell::get).unwrap_or(false);
                if active {
                    let _ = TL_ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                    let _ = TL_ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
                }
                in_hook.set(false);
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct MeasureGuard;

impl MeasureGuard {
    fn start() -> Self {
        TL_ALLOC_COUNT.with(|c| c.set(0));
        TL_ALLOC_BYTES.with(|b| b.set(0));
        IN_MEASURE.with(|m| m.set(true));
        Self
    }

    fn finish(self) -> (usize, usize) {
        IN_MEASURE.with(|m| m.set(false));
        let res = (
            TL_ALLOC_COUNT.with(Cell::get),
            TL_ALLOC_BYTES.with(Cell::get),
        );
        core::mem::forget(self);
        res
    }
}

impl Drop for MeasureGuard {
    fn drop(&mut self) {
        let _ = IN_MEASURE.try_with(|m| m.set(false));
    }
}

fn synthetic_gru_bytes(in_dim: usize, hidden: usize, n_gru: usize) -> Vec<u8> {
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut next = || -> f32 {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * 0.05
    };
    let mut buf = Vec::new();
    buf.extend_from_slice(FPINST09_MAGIC);
    let flags = 1 | 2 | FLAG_IS_GRU;
    for w in [
        FPINST09_VERSION,
        flags,
        in_dim as u32,
        hidden as u32,
        n_gru as u32,
        FPINST04_POSE_OUT as u32,
        FPINST04_AUX_OUT as u32,
        144u32,
        4u32,
    ] {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    let src = b"zero-alloc-test";
    buf.extend_from_slice(&(src.len() as u32).to_le_bytes());
    buf.extend_from_slice(src);
    let meta = br#"{"phase_contact_aux":true}"#;
    buf.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    buf.extend_from_slice(meta);
    for _ in 0..in_dim {
        buf.extend_from_slice(&0.0f32.to_le_bytes());
    }
    for _ in 0..in_dim {
        buf.extend_from_slice(&1.0f32.to_le_bytes());
    }
    for (li, lo) in [
        (in_dim, hidden),
        (hidden, hidden),
        (hidden, FPINST04_POSE_OUT + FPINST04_AUX_OUT),
    ] {
        for _ in 0..(lo * li + lo) {
            buf.extend_from_slice(&next().to_le_bytes());
        }
    }
    for _ in 0..n_gru {
        for _ in 0..(2 * 3 * hidden * hidden + 2 * 3 * hidden) {
            buf.extend_from_slice(&next().to_le_bytes());
        }
    }
    for _ in 0..2 {
        for _ in 0..(4 * 12 + 2 * 4 * hidden) {
            buf.extend_from_slice(&next().to_le_bytes());
        }
    }
    buf
}

#[test]
fn fpinst09_zero_alloc_over_200_steady_state_frames() {
    // Positive control: prove the thread-local counter observes real heap allocs.
    let probe = MeasureGuard::start();
    let boxed = black_box(Box::new([0u8; 64]));
    let (probe_c, probe_b) = probe.finish();
    drop(boxed);
    assert_eq!((probe_c, probe_b), (1, 64), "thread-local counter must observe heap allocs");

    let real_f16 = Path::new(
        "/Users/xmacbookm5/Projects/_artifacts/foreplay/instinct-ct42/ct42_b_fpinst09_gru2x512.fpinst09_f16",
    );
    let bytes = if real_f16.exists() {
        std::fs::read(real_f16).expect("read real f16")
    } else {
        synthetic_gru_bytes(96, 64, 2)
    };
    let model = FpinstGruModel::from_bytes(&bytes).expect("parse model");
    let mut state = model.new_state();
    let mut feat = CausalFeatureState::new();
    let style = StyleVector::from_array([0.1, 0.0, 0.3, 0.0, 0.0, 0.2, 0.0, 0.0, 0.1, 0.2, 0.4, 0.1]);
    let dt = 1.0 / 60.0;

    // Warmup 10 frames (populates FiLM style cache + CausalFeatureState).
    for t in 0..10 {
        let kin18: [f32; KIN_BASE_DIM] =
            core::array::from_fn(|k| ((t * 11 + k * 5) as f32 * 0.13).sin() * 0.3);
        let hips = [t as f32 * 0.02, 0.92 + (t as f32 * 0.2).sin() * 0.03, 0.0];
        let _ = black_box(
            model
                .step_causal(&mut feat, &kin18, hips, 0.84, &style, dt, &mut state)
                .expect("warmup step"),
        );
    }

    let guard = MeasureGuard::start();
    for t in 10..210 {
        let kin18: [f32; KIN_BASE_DIM] =
            core::array::from_fn(|k| ((t * 11 + k * 5) as f32 * 0.13).sin() * 0.3);
        let hips = [t as f32 * 0.02, 0.92 + (t as f32 * 0.2).sin() * 0.03, 0.0];
        let out = model
            .step_causal(&mut feat, &kin18, hips, 0.84, &style, dt, &mut state)
            .expect("steady step");
        black_box(out);
    }
    let (count, bytes_alloc) = guard.finish();
    assert_eq!(
        (count, bytes_alloc),
        (0, 0),
        "expected zero heap allocations over 200 steady-state frames, got {count} allocs ({bytes_alloc} B)"
    );
}

#[test]
fn fpinst09_release_bench_m5() {
    let real_f16 = Path::new(
        "/Users/xmacbookm5/Projects/_artifacts/foreplay/instinct-ct42/ct42_b_fpinst09_gru2x512.fpinst09_f16",
    );
    if !real_f16.exists() {
        eprintln!("skipping M5 bench: artifact absent");
        return;
    }
    let bytes = std::fs::read(real_f16).expect("read f16");
    let model = FpinstGruModel::from_bytes(&bytes).expect("parse f16");
    let mut state = model.new_state();
    let mut feat = CausalFeatureState::new();
    let neutral = StyleVector::default();
    let styled =
        StyleVector::from_array([0.2, 0.1, 0.5, 0.05, 0.0, 0.4, 0.15, 0.0, 0.3, 0.25, 0.6, 0.1]);
    let dt = 1.0 / 60.0;

    for (label, style) in [("neutral", &neutral), ("styled_cached", &styled)] {
        state.reset();
        feat.reset();
        for t in 0..50 {
            let kin18: [f32; KIN_BASE_DIM] =
                core::array::from_fn(|k| ((t * 11 + k * 5) as f32 * 0.13).sin() * 0.3);
            let hips = [t as f32 * 0.02, 0.92, 0.0];
            black_box(
                model
                    .step_causal(&mut feat, &kin18, hips, 0.84, style, dt, &mut state)
                    .expect("warmup"),
            );
        }
        let n_iters = 500usize;
        let mut samples_us = Vec::with_capacity(n_iters);
        let guard = MeasureGuard::start();
        for t in 0..n_iters {
            let kin18: [f32; KIN_BASE_DIM] =
                core::array::from_fn(|k| ((t * 11 + k * 5) as f32 * 0.13).sin() * 0.3);
            let hips = [t as f32 * 0.02, 0.92 + (t as f32 * 0.1).sin() * 0.02, 0.0];
            let t0 = Instant::now();
            let out = model
                .step_causal(&mut feat, &kin18, hips, 0.84, style, dt, &mut state)
                .expect("bench step");
            black_box(out);
            samples_us.push(t0.elapsed().as_nanos() as f64 / 1000.0);
        }
        let (ac, ab) = guard.finish();
        samples_us.sort_by(|a, b| a.total_cmp(b));
        let min = samples_us[0];
        let p50 = samples_us[n_iters / 2];
        let p99 = samples_us[(n_iters * 99) / 100];
        eprintln!(
            "[M5 BENCH {label}] min={min:.1} us  p50={p50:.1} us  p99={p99:.1} us  allocs={ac} ({ab} B)"
        );
        assert_eq!((ac, ab), (0, 0), "benchmark loop allocated");
    }
}
