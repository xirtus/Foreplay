// SPDX-License-Identifier: GPL-3.0-only

//! Zero-allocation and latency performance gate for `foreplay-physiology`.
//!
//! ```sh
//! cargo run -p foreplay-physiology --release --features "skin,people" --example physiology_perf_gate
//! ```

use foreplay_physiology::{Activity, Physiology, Subject};
#[cfg(feature = "skin")]
use foreplay_physiology::skin::LivingBody;
#[cfg(feature = "skin")]
use foreplay_skin::Surroundings;
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates all allocation operations verbatim to `std::alloc::System`
// while atomically incrementing `ALLOC_COUNT` on `alloc` and `realloc`.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Caller upholds `GlobalAlloc::alloc` layout invariants.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller upholds `GlobalAlloc::dealloc` pointer and layout invariants.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Caller upholds `GlobalAlloc::realloc` invariants.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

const WARMUP_STEPS: usize = 600;
const BENCH_STEPS: usize = 100_000;
const DT: f32 = 1.0 / 60.0;
const MAX_PHYS_US: f64 = 2.0;
#[cfg(feature = "skin")]
const MAX_LIVING_US: f64 = 3.5;

fn main() {
    let run = Activity::run(3.2);
    let mut phys = Physiology::new(Subject::default());
    for _ in 0..WARMUP_STEPS {
        phys.advance(DT, &run);
    }

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    let t0 = Instant::now();
    for _ in 0..BENCH_STEPS {
        phys.advance(black_box(DT), black_box(&run));
    }
    let phys_elapsed = t0.elapsed();
    let phys_allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let phys_us = phys_elapsed.as_secs_f64() * 1.0e6 / BENCH_STEPS as f64;
    let phys_hr = black_box(phys.blood.heart_bpm);

    #[cfg(feature = "skin")]
    let (living_us, living_allocs, living_core) = {
        let air = Surroundings::at(28.0);
        let mut body = LivingBody::new(Subject::default());
        for _ in 0..WARMUP_STEPS {
            body.step(DT, &run, &air);
        }

        ALLOC_COUNT.store(0, Ordering::SeqCst);
        let t1 = Instant::now();
        for _ in 0..BENCH_STEPS {
            body.step(black_box(DT), black_box(&run), black_box(&air));
        }
        let living_elapsed = t1.elapsed();
        let living_allocs = ALLOC_COUNT.load(Ordering::SeqCst);
        let living_us = living_elapsed.as_secs_f64() * 1.0e6 / BENCH_STEPS as f64;
        let living_core = black_box(body.skin.core_c);
        (living_us, living_allocs, living_core)
    };

    println!(
        "Physiology::advance(1/60s): {phys_us:.3} us/step  allocs={phys_allocs}  hr={phys_hr:.1}"
    );
    assert_eq!(phys_allocs, 0, "Physiology::advance allocated on the heap");
    assert!(
        phys_us <= MAX_PHYS_US,
        "Physiology::advance too slow: {phys_us:.3} us > {MAX_PHYS_US:.1} us"
    );

    #[cfg(feature = "skin")]
    {
        println!(
            "LivingBody::step(1/60s):    {living_us:.3} us/step  allocs={living_allocs}  core={living_core:.2}C"
        );
        assert_eq!(living_allocs, 0, "LivingBody::step allocated on the heap");
        assert!(
            living_us <= MAX_LIVING_US,
            "LivingBody::step too slow: {living_us:.3} us > {MAX_LIVING_US:.1} us"
        );
    }
}
