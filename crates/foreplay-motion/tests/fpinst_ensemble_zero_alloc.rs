// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-allocation proof for `FpinstEnsemble` + `eval_fpinst_ensemble_causal`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use foreplay_motion::flow_engine::{
    ContactHysteresis, EnsembleCombineMode, EventSink, FPINST04_AUX_OUT, FPINST04_FUSED_OUT,
    FPINST04_POSE_OUT, FPINST04_TILE_ALIGN, FPINST04_VERSION, FPINST08_IN, FPINST08_MAGIC,
    FlowBus, FlowEngine, FpinstEnsemble, FpinstEnsembleState, FpinstModel, KIN_BASE_DIM,
    MlpScratch, PoseFrame, StyleVector, eval_fpinst_ensemble_causal,
};
use foreplay_motion::instinct::SkeletonJointMap;

struct CountingAlloc;

static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn synth_fpinst08(hidden: usize, seed: u32) -> FpinstModel {
    let sizes = [FPINST08_IN, hidden, hidden, FPINST04_FUSED_OUT];
    let meta = r#"{"phase_contact_aux":true}"#;
    let mut buf = Vec::new();
    buf.extend_from_slice(FPINST08_MAGIC);
    buf.extend_from_slice(&FPINST04_VERSION.to_le_bytes());
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&(sizes.len() as u32).to_le_bytes());
    for s in sizes {
        buf.extend_from_slice(&(s as u32).to_le_bytes());
    }
    buf.extend_from_slice(&(FPINST04_POSE_OUT as u32).to_le_bytes());
    buf.extend_from_slice(&(FPINST04_AUX_OUT as u32).to_le_bytes());
    let tile_pad = FPINST04_FUSED_OUT.div_ceil(FPINST04_TILE_ALIGN) * FPINST04_TILE_ALIGN;
    buf.extend_from_slice(&(tile_pad as u32).to_le_bytes());
    let src = b"zero-alloc-test";
    buf.extend_from_slice(&(src.len() as u32).to_le_bytes());
    buf.extend_from_slice(src);
    buf.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    buf.extend_from_slice(meta.as_bytes());
    for _ in 0..FPINST08_IN {
        buf.extend_from_slice(&0.0f32.to_le_bytes());
    }
    for _ in 0..FPINST08_IN {
        buf.extend_from_slice(&1.0f32.to_le_bytes());
    }
    let mut x = seed.wrapping_add(1);
    for pair in sizes.windows(2) {
        let (li, lo) = (pair[0], pair[1]);
        for _ in 0..(lo * li + lo) {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            let f = ((x >> 16) as f32 / 65535.0 - 0.5) * 0.1;
            buf.extend_from_slice(&f.to_le_bytes());
        }
    }
    FpinstModel::from_bytes(&buf).expect("valid synth FPINST08")
}

#[test]
fn ensemble_step_performs_zero_heap_allocations() {
    let ens = FpinstEnsemble::new(
        vec![synth_fpinst08(64, 1), synth_fpinst08(64, 2), synth_fpinst08(64, 3)],
        EnsembleCombineMode::IndepLogit,
    )
    .expect("valid 3-member ensemble");

    let mut engine = FlowEngine::new(28);
    let mut state = FpinstEnsembleState::new();
    let mut scratch = MlpScratch::new();
    let mut hyst = ContactHysteresis::default();
    let bus = FlowBus::default();
    let style = StyleVector::default();
    let joint_map = SkeletonJointMap {
        joints: core::array::from_fn(|k| Some(k + 1)),
        root: Some(0),
    };
    let mut pose = PoseFrame::new(28);
    let mut events = EventSink::new();
    let kin = [0.15f32; KIN_BASE_DIM];

    // Warmup one frame before enabling allocation tracking.
    let _ = eval_fpinst_ensemble_causal(
        &mut engine,
        &ens,
        &mut state,
        &kin,
        [0.0, 0.92, 0.0],
        0.84,
        &style,
        1.5,
        1.0 / 30.0,
        &joint_map,
        &mut scratch,
        &mut hyst,
        &bus,
        &mut pose,
        &mut events,
    )
    .expect("warmup");

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACK.store(true, Ordering::SeqCst);

    for t in 1..201 {
        let hp = [0.0, 0.92 + 0.02 * (t as f32 * 0.2).sin(), t as f32 * 0.04];
        let res = eval_fpinst_ensemble_causal(
            &mut engine,
            &ens,
            &mut state,
            &kin,
            hp,
            0.84,
            &style,
            1.5,
            1.0 / 30.0,
            &joint_map,
            &mut scratch,
            &mut hyst,
            &bus,
            &mut pose,
            &mut events,
        );
        core::hint::black_box(res);
    }

    TRACK.store(false, Ordering::SeqCst);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    assert_eq!(count, 0, "expected 0 heap allocs, got {count} ({bytes} B)");
    assert_eq!(bytes, 0, "expected 0 heap bytes, got {bytes}");
}
