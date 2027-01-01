// SPDX-License-Identifier: GPL-3.0-only

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;

use foreplay_verifier::zero_alloc_gate::{
    AllocationGateVerdict, HotPathBudgetGate, TimingBudgetVerdict, assert_zero_allocs,
    is_alloc_counter_installed, measure_heap_allocs, record_heap_alloc,
};

struct GateCountingAllocator;

// SAFETY: Every allocator method delegates unmodified pointer/layout arguments to `System`.
// `record_heap_alloc` updates only a const-initialized `AtomicBool` and `thread_local! Cell`
// and never invokes the global allocator.
unsafe impl GlobalAlloc for GateCountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_heap_alloc(layout.size());
        // SAFETY: Caller upholds `GlobalAlloc::alloc` layout invariants.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Pointer and layout match a live `System` allocation.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_heap_alloc(new_size);
        // SAFETY: Caller upholds `GlobalAlloc::realloc` invariants.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: GateCountingAllocator = GateCountingAllocator;

#[test]
fn allocator_probe_catches_real_heap_allocations_and_fails_loudly() {
    assert!(
        is_alloc_counter_installed(),
        "GateCountingAllocator must be detected automatically"
    );

    let (sum, delta) = measure_heap_allocs(|| {
        let v = black_box(vec![7_u64; 64]);
        v.iter().sum::<u64>()
    });
    assert_eq!(sum, 7 * 64);
    assert!(delta.instrumented);
    assert!(
        delta.allocs >= 1 && delta.bytes >= 64 * std::mem::size_of::<u64>() as u64,
        "expected real heap allocation telemetry, got {delta:?}"
    );

    let leaked_panic = std::panic::catch_unwind(|| {
        assert_zero_allocs("intentional_hot_path_leak", || {
            let v = black_box(Vec::<u8>::with_capacity(128));
            black_box(v.capacity())
        })
    });
    assert!(
        leaked_panic.is_err(),
        "assert_zero_allocs MUST panic loudly when a hot path allocates"
    );

    let clean_val = assert_zero_allocs("stack_only_hot_path", || black_box(40_u64) + 2);
    assert_eq!(clean_val, 42);
}

#[test]
fn survival_1000hz_gate_enforces_real_zero_allocs_in_debug_and_release() {
    let gate = HotPathBudgetGate::new().with_strict_alloc_enforcement();
    let report = gate.verify_survival_1000hz_gate(1000, 100, 10);

    assert!(
        report.alloc_instrumented,
        "report must reflect active #[global_allocator] instrumentation"
    );
    assert_eq!(
        report.allocation_verdict,
        AllocationGateVerdict::Passed,
        "SurvivalTickServer::tick_1000hz allocated on steady-state hot path: {}",
        report.notes
    );
    assert!(report.allocation_pass);
    assert_eq!(report.heap_allocs_observed, 0);
    assert_eq!(report.heap_bytes_observed, 0);
    assert!(
        report.passed,
        "survival 1000Hz gate failed: {}",
        report.notes
    );

    if cfg!(debug_assertions) {
        assert_eq!(report.timing_pass, TimingBudgetVerdict::SkippedInDebug);
    } else {
        assert_eq!(report.timing_pass, TimingBudgetVerdict::Passed);
    }
}

#[test]
fn render_1000fps_pipeline_gate_enforces_real_zero_allocs_in_debug_and_release() {
    let gate = HotPathBudgetGate::new().with_strict_alloc_enforcement();
    let report = gate.verify_1000fps_pipeline_gate(4096, 250);

    assert!(report.alloc_instrumented);
    assert_eq!(
        report.allocation_verdict,
        AllocationGateVerdict::Passed,
        "FrameBudget1000FpsEngine::execute_pipelined_frame allocated on steady-state hot path: {}",
        report.notes
    );
    assert!(report.allocation_pass);
    assert_eq!(report.heap_allocs_observed, 0);
    assert_eq!(report.heap_bytes_observed, 0);
    assert_eq!(report.timing_pass, TimingBudgetVerdict::Passed);
    assert!(
        report.passed,
        "1000 FPS pipeline gate failed: {}",
        report.notes
    );
}

#[test]
fn spatial_bubble_rollback_gate_reports_real_measured_alloc_telemetry() {
    let gate = HotPathBudgetGate::new().with_strict_alloc_enforcement();
    let report = gate.verify_spatial_bubble_rollback_gate(16, 64, 8);

    assert!(report.passed, "rollback gate failed: {}", report.notes);
    assert!(report.alloc_instrumented);
    assert_eq!(report.allocation_verdict, AllocationGateVerdict::NotApplicable);
    assert_eq!(report.timing_pass, TimingBudgetVerdict::NotApplicable);
    assert!(
        report.heap_allocs_observed > 0 && report.heap_bytes_observed > 0,
        "rollback snapshots clone actor Vecs; telemetry must report real non-zero allocations: {}",
        report.notes
    );
}
