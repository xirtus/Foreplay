// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-allocation proof for `FpinstEnsemble`, `eval_fpinst_ensemble_causal`,
//! and `4L×1024` `FPINST08` / `FPINST8H` (`f16`) models.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use foreplay_motion::flow_engine::{
    ContactHysteresis, EnsembleCombineMode, EventSink, FPINST04_AUX_OUT, FPINST04_FUSED_OUT,
    FPINST04_POSE_OUT, FPINST04_TILE_ALIGN, FPINST04_VERSION, FPINST08_IN, FPINST08_MAGIC,
    FPINST8H_MAGIC, FlatMlpError, FlowBus, FlowEngine, FpinstEnsemble, FpinstEnsembleState,
    FpinstModel, KIN_BASE_DIM, MlpScratch, PoseFrame, STYLE_RANK, StyleVector,
    eval_fpinst_ensemble_causal, style_cond,
};
use foreplay_motion::instinct::SkeletonJointMap;

struct CountingAlloc;

thread_local! {
    static IN_MEASURE: Cell<bool> = const { Cell::new(false) };
    static IN_HOOK: Cell<bool> = const { Cell::new(false) };
    static TL_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static TL_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = IN_HOOK.try_with(|in_hook| {
            if !in_hook.replace(true) {
                if IN_MEASURE.try_with(Cell::get).unwrap_or(false) {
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
        let res = (TL_ALLOC_COUNT.with(Cell::get), TL_ALLOC_BYTES.with(Cell::get));
        core::mem::forget(self);
        res
    }
}

impl Drop for MeasureGuard {
    fn drop(&mut self) {
        let _ = IN_MEASURE.try_with(|m| m.set(false));
    }
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return if mant == 0 { sign | 0x7C00 } else { sign | 0x7E00 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let full = mant | 0x0080_0000;
        let shift = (-14 - unbiased + 13) as u32;
        let rounded = (full + (1u32 << (shift - 1))) >> shift;
        return sign | (rounded as u16);
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_mant = ((mant + 0x0000_1000) >> 13) as u16;
    sign | h_exp.wrapping_add(h_mant)
}

fn synth_fpinst08_bytes(sizes: &[usize], is_f16: bool, with_adapters: bool, seed: u32) -> Vec<u8> {
    let meta = r#"{"phase_contact_aux":true}"#;
    let mut flags = 2u32; // FLAG_PHASE_CONTACT_AUX
    if with_adapters {
        flags |= 1u32; // FLAG_HAS_ADAPTERS
    }
    if is_f16 {
        flags |= 4u32; // FLAG_F16_PAYLOAD
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(if is_f16 { FPINST8H_MAGIC } else { FPINST08_MAGIC });
    buf.extend_from_slice(&FPINST04_VERSION.to_le_bytes());
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&(sizes.len() as u32).to_le_bytes());
    for &s in sizes {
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
    for _ in 0..sizes[0] {
        buf.extend_from_slice(&0.0f32.to_le_bytes());
    }
    for _ in 0..sizes[0] {
        buf.extend_from_slice(&1.0f32.to_le_bytes());
    }
    let mut x = seed.wrapping_add(1);
    let mut push_val = |f: f32| {
        if is_f16 {
            buf.extend_from_slice(&f32_to_f16_bits(f).to_le_bytes());
        } else {
            buf.extend_from_slice(&f.to_le_bytes());
        }
    };
    for pair in sizes.windows(2) {
        let (li, lo) = (pair[0], pair[1]);
        for _ in 0..(lo * li + lo) {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            let f = ((x >> 16) as f32 / 65535.0 - 0.5) * 0.04;
            push_val(f);
        }
    }
    if with_adapters {
        buf.extend_from_slice(&(STYLE_RANK as u32).to_le_bytes());
        buf.extend_from_slice(&(StyleVector::DIM as u32).to_le_bytes());
        for &h in &sizes[1..sizes.len() - 1] {
            for _ in 0..(STYLE_RANK * StyleVector::DIM + 2 * STYLE_RANK * h) {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                let f = ((x >> 16) as f32 / 65535.0 - 0.5) * 0.05;
                push_val(f);
            }
        }
    }
    buf
}

fn synth_fpinst08(hidden: usize, seed: u32) -> FpinstModel {
    let sizes = [FPINST08_IN, hidden, hidden, FPINST04_FUSED_OUT];
    FpinstModel::from_bytes(&synth_fpinst08_bytes(&sizes, false, false, seed))
        .expect("valid synth FPINST08")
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

    let guard = MeasureGuard::start();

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

    let (count, bytes) = guard.finish();
    assert_eq!(count, 0, "expected 0 heap allocs, got {count} ({bytes} B)");
    assert_eq!(bytes, 0, "expected 0 heap bytes, got {bytes}");
}

#[test]
fn fpinst08_and_8h_4x1024_step_perform_zero_heap_allocations() {
    let sizes = [FPINST08_IN, 1024, 1024, 1024, 1024, FPINST04_FUSED_OUT];
    let joint_map = SkeletonJointMap {
        joints: core::array::from_fn(|k| Some(k + 1)),
        root: Some(0),
    };
    let style = style_cond::superhero();
    let inp: [f32; FPINST08_IN] = core::array::from_fn(|i| (i as f32 * 0.17).sin() * 0.5);
    let bus = FlowBus::default();

    for (label, is_f16) in [("FPINST08", false), ("FPINST8H", true)] {
        let bytes = synth_fpinst08_bytes(&sizes, is_f16, true, if is_f16 { 42 } else { 7 });
        let model = FpinstModel::from_bytes(&bytes)
            .unwrap_or_else(|e| panic!("{label} 4Lx1024 failed to load: {e}"));
        assert_eq!(model.mlp().sizes, sizes);

        let mut engine = FlowEngine::new(28);
        let mut scratch = MlpScratch::new();
        let mut hyst = ContactHysteresis::default();
        let mut pose = PoseFrame::new(28);
        let mut events = EventSink::new();

        // Warmup populates StyleCache on 4L×1024 (4096 padded hidden neurons).
        let (aux0, _locks0) = engine.step_fpinst_aux(
            &model,
            &inp,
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
        assert!(aux0.sin_phase.is_finite() && aux0.cos_phase.is_finite());
        assert_eq!(scratch.style_cache.misses(), 1, "{label} 4Lx1024 must populate StyleCache");

        let guard = MeasureGuard::start();
        for _ in 0..4 {
            let res = engine.step_fpinst_aux(
                &model,
                &inp,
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
        let (count, alloc_bytes) = guard.finish();
        assert_eq!(count, 0, "{label} 4Lx1024 expected 0 heap allocs, got {count} ({alloc_bytes} B)");
        assert_eq!(alloc_bytes, 0, "{label} 4Lx1024 expected 0 heap bytes, got {alloc_bytes}");
        assert_eq!(scratch.style_cache.hits(), 4, "{label} 4Lx1024 must hit StyleCache");
    }

    // Width 1025 must remain rejected cleanly.
    let bad_sizes = [FPINST08_IN, 1025, FPINST04_FUSED_OUT];
    let bad_bytes = synth_fpinst08_bytes(&bad_sizes, false, false, 9);
    assert_eq!(FpinstModel::from_bytes(&bad_bytes), Err(FlatMlpError::InvalidDimension(1025)));
}
