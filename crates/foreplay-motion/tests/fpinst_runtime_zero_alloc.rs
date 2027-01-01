// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Unified zero-allocation `#[global_allocator]` gate covering every
//! `FpinstRuntime` variant: `FPINST04`, `FPINST05`/`5H`, `FPINST06`/`6H`,
//! `FPINST07`/`7H` (`v1`/`v2`), `FPINST08`/`8H`, `FPINST09`/`9H`,
//! `FPINST10`/`AH`, and `FpinstEnsemble` (`IndepLogit`, `ClosedLogit`,
//! `ClosedProb`).

use foreplay_motion::flow_engine::{
    EnsembleCombineMode, FLAG_IS_DUAL, FLAG_IS_GRU, FPINST03_MAGIC, FPINST04_AUX_OUT,
    FPINST04_FUSED_OUT, FPINST04_IN, FPINST04_MAGIC, FPINST04_POSE_OUT, FPINST04_TILE_ALIGN,
    FPINST04_VERSION, FPINST05_IN, FPINST05_MAGIC, FPINST5H_MAGIC, FPINST06_IN, FPINST06_MAGIC,
    FPINST6H_MAGIC, FPINST07_IN, FPINST07_MAGIC, FPINST7H_MAGIC, FPINST08_IN, FPINST08_MAGIC,
    FPINST8H_MAGIC, FPINST09_IN, FPINST09_MAGIC, FPINST09_VERSION, FPINST9H_MAGIC, FPINST10_IN,
    FPINST10_MAGIC, FPINST10_VERSION, FPINSTAH_MAGIC, FpinstDualSchema, FpinstGruSchema,
    FpinstKind, FpinstRuntime, FpinstRuntimeError, FpinstSchema, KIN_BASE_DIM, RootVariant,
    STYLE_RANK, StyleVector, style_cond,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::path::Path;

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

fn next_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * 0.04
}

fn f32_to_f16_bits(x: f32) -> u16 {
    if x == 0.0 {
        return 0;
    }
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

fn push_scalar(buf: &mut Vec<u8>, value: f32, is_f16: bool) {
    if is_f16 {
        buf.extend_from_slice(&f32_to_f16_bits(value).to_le_bytes());
    } else {
        buf.extend_from_slice(&value.to_le_bytes());
    }
}

fn synth_flat_bytes(
    magic: &[u8; 8],
    in_dim: usize,
    hidden: usize,
    is_f16: bool,
    meta: &str,
    seed: u64,
) -> Vec<u8> {
    let mut rng = seed;
    let sizes = [in_dim, hidden, hidden, FPINST04_FUSED_OUT];
    let flags = 1u32 | 2u32 | if is_f16 { 4u32 } else { 0u32 };
    let mut buf = Vec::new();
    buf.extend_from_slice(magic);
    buf.extend_from_slice(&FPINST04_VERSION.to_le_bytes());
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&(sizes.len() as u32).to_le_bytes());
    for s in sizes {
        buf.extend_from_slice(&(s as u32).to_le_bytes());
    }
    buf.extend_from_slice(&(FPINST04_POSE_OUT as u32).to_le_bytes());
    buf.extend_from_slice(&(FPINST04_AUX_OUT as u32).to_le_bytes());
    let tile_pad = FPINST04_FUSED_OUT.div_ceil(FPINST04_TILE_ALIGN) * FPINST04_TILE_ALIGN;
    buf.extend_from_slice(&(tile_pad as u32).to_le_bytes());
    let src = b"runtime-zero-alloc-flat";
    buf.extend_from_slice(&(src.len() as u32).to_le_bytes());
    buf.extend_from_slice(src);
    buf.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    buf.extend_from_slice(meta.as_bytes());
    for _ in 0..in_dim {
        buf.extend_from_slice(&0.0f32.to_le_bytes());
    }
    for _ in 0..in_dim {
        buf.extend_from_slice(&1.0f32.to_le_bytes());
    }
    for pair in sizes.windows(2) {
        let (li, lo) = (pair[0], pair[1]);
        for _ in 0..(lo * li + lo) {
            push_scalar(&mut buf, next_f32(&mut rng), is_f16);
        }
    }
    buf.extend_from_slice(&(STYLE_RANK as u32).to_le_bytes());
    buf.extend_from_slice(&(StyleVector::DIM as u32).to_le_bytes());
    for &h in &sizes[1..sizes.len() - 1] {
        for _ in 0..(STYLE_RANK * StyleVector::DIM + 2 * STYLE_RANK * h) {
            push_scalar(&mut buf, next_f32(&mut rng), is_f16);
        }
    }
    buf
}

fn synth_gru_bytes(magic: &[u8; 8], in_dim: usize, hidden: usize, n_gru: usize, is_f16: bool, seed: u64) -> Vec<u8> {
    let mut rng = seed;
    let mut buf = Vec::new();
    buf.extend_from_slice(magic);
    let flags = 1u32 | 2u32 | if is_f16 { 4u32 } else { 0u32 } | FLAG_IS_GRU;
    for w in [
        FPINST09_VERSION,
        flags,
        in_dim as u32,
        hidden as u32,
        n_gru as u32,
        FPINST04_POSE_OUT as u32,
        FPINST04_AUX_OUT as u32,
        144u32,
        STYLE_RANK as u32,
    ] {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    let src = b"runtime-zero-alloc-gru";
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
        (hidden, FPINST04_FUSED_OUT),
    ] {
        for _ in 0..(lo * li + lo) {
            push_scalar(&mut buf, next_f32(&mut rng), is_f16);
        }
    }
    for _ in 0..n_gru {
        for _ in 0..(2 * 3 * hidden * hidden + 2 * 3 * hidden) {
            push_scalar(&mut buf, next_f32(&mut rng), is_f16);
        }
    }
    for _ in 0..2 {
        for _ in 0..(STYLE_RANK * StyleVector::DIM + 2 * STYLE_RANK * hidden) {
            push_scalar(&mut buf, next_f32(&mut rng), is_f16);
        }
    }
    buf
}

fn synth_dual_bytes(
    magic: &[u8; 8],
    in_dim: usize,
    gru_h: usize,
    n_gru: usize,
    mlp_sizes: &[usize],
    is_f16: bool,
    seed: u64,
) -> Vec<u8> {
    let mut rng = seed;
    let mut buf = Vec::new();
    buf.extend_from_slice(magic);
    let flags = 1u32 | 2u32 | if is_f16 { 4u32 } else { 0u32 } | FLAG_IS_DUAL;
    for w in [
        FPINST10_VERSION,
        flags,
        in_dim as u32,
        gru_h as u32,
        n_gru as u32,
        mlp_sizes.len() as u32,
        FPINST04_POSE_OUT as u32,
        FPINST04_AUX_OUT as u32,
        144u32,
        STYLE_RANK as u32,
        StyleVector::DIM as u32,
        0u32,
    ] {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    for &sz in mlp_sizes {
        buf.extend_from_slice(&(sz as u32).to_le_bytes());
    }
    let src = b"runtime-zero-alloc-dual";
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
        (in_dim, gru_h),
        (gru_h, gru_h),
        (gru_h, FPINST04_AUX_OUT),
        (gru_h, FPINST04_POSE_OUT),
    ] {
        for _ in 0..(lo * li + lo) {
            push_scalar(&mut buf, next_f32(&mut rng), is_f16);
        }
    }
    for _ in 0..n_gru {
        for _ in 0..(2 * 3 * gru_h * gru_h + 2 * 3 * gru_h) {
            push_scalar(&mut buf, next_f32(&mut rng), is_f16);
        }
    }
    for _ in 0..2 {
        for _ in 0..(STYLE_RANK * StyleVector::DIM + 2 * STYLE_RANK * gru_h) {
            push_scalar(&mut buf, next_f32(&mut rng), is_f16);
        }
    }
    for win in mlp_sizes.windows(2) {
        for _ in 0..(win[1] * win[0] + win[1]) {
            push_scalar(&mut buf, next_f32(&mut rng), is_f16);
        }
    }
    for &h in &mlp_sizes[1..mlp_sizes.len() - 1] {
        for _ in 0..(STYLE_RANK * StyleVector::DIM + 2 * STYLE_RANK * h) {
            push_scalar(&mut buf, next_f32(&mut rng), is_f16);
        }
    }
    for _ in 0..FPINST04_POSE_OUT {
        push_scalar(&mut buf, next_f32(&mut rng), is_f16);
    }
    buf
}

fn assert_zero_alloc_causal(label: &str, runtime: &FpinstRuntime, expected_kind: FpinstKind, expected_var: RootVariant) {
    assert_eq!(runtime.kind(), expected_kind, "{label}: kind mismatch");
    assert_eq!(runtime.root_variant(), Some(expected_var), "{label}: root_variant mismatch");
    assert!(runtime.is_causal(), "{label}: expected causal");
    assert_eq!(runtime.pose_out(), FPINST04_POSE_OUT);
    assert_eq!(runtime.aux_out(), FPINST04_AUX_OUT);
    let meta = runtime.metadata();
    assert_eq!(meta.kind, expected_kind);
    assert_eq!(meta.in_dim, runtime.in_dim());

    let mut state = runtime.new_state();
    let style = style_cond::superhero();
    let mut out_pose = [0.0f32; FPINST04_POSE_OUT];
    let mut out_aux = [0.0f32; FPINST04_AUX_OUT];
    let dt = 1.0 / 60.0;

    for t in 0..8 {
        let kin18: [f32; KIN_BASE_DIM] =
            core::array::from_fn(|k| ((t * 13 + k * 7) as f32 * 0.11).sin() * 0.35);
        let hips = [t as f32 * 0.02, 0.92 + (t as f32 * 0.19).sin() * 0.04, 0.0];
        runtime
            .step_causal(&mut state, &kin18, hips, 0.84, &style, dt, &mut out_pose, &mut out_aux)
            .unwrap_or_else(|e| panic!("{label}: warmup step failed: {e}"));
    }

    let guard = MeasureGuard::start();
    for t in 8..68 {
        let kin18: [f32; KIN_BASE_DIM] =
            core::array::from_fn(|k| ((t * 13 + k * 7) as f32 * 0.11).sin() * 0.35);
        let hips = [t as f32 * 0.02, 0.92 + (t as f32 * 0.19).sin() * 0.04, 0.0];
        runtime
            .step_causal(&mut state, &kin18, hips, 0.84, &style, dt, &mut out_pose, &mut out_aux)
            .unwrap_or_else(|e| panic!("{label}: steady step failed: {e}"));
        black_box((&out_pose, &out_aux));
    }
    let (count, alloc_bytes) = guard.finish();
    assert_eq!(
        (count, alloc_bytes),
        (0, 0),
        "{label}: expected 0 heap allocs over 60 steady-state frames, got {count} ({alloc_bytes} B)"
    );
    assert!(out_pose.iter().all(|v| v.is_finite()), "{label}: non-finite pose");
    assert!(out_aux.iter().all(|v| v.is_finite()), "{label}: non-finite aux");
    let phase_norm = out_aux[0].hypot(out_aux[1]);
    assert!((phase_norm - 1.0).abs() < 1e-4, "{label}: phase norm {phase_norm}");
    assert!((0.0..=1.0).contains(&out_aux[2]), "{label}: lc out of [0,1]");
    assert!((0.0..=1.0).contains(&out_aux[3]), "{label}: rc out of [0,1]");

    state.reset();
    let kin0 = [0.0f32; KIN_BASE_DIM];
    runtime
        .step_causal(&mut state, &kin0, [0.0, 0.92, 0.0], 0.84, &style, dt, &mut out_pose, &mut out_aux)
        .expect("post-reset step");
    assert!(out_pose.iter().all(|v| v.is_finite()));
}

#[test]
fn fpinst_runtime_all_magics_and_ensemble_are_zero_alloc() {
    // Positive control: prove the thread-local counter observes real heap allocs.
    let probe = MeasureGuard::start();
    let boxed = black_box(Box::new([0u8; 64]));
    let (probe_c, probe_b) = probe.finish();
    drop(boxed);
    assert_eq!((probe_c, probe_b), (1, 64), "counter must observe real allocs");

    let meta = r#"{"phase_contact_aux":true}"#;
    let meta_v2 = r#"{"phase_contact_aux":true,"root_variant":"v2"}"#;

    // 1. FPINST04 (non-causal 18d): step_raw is zero-alloc, step_causal rejects cleanly.
    {
        let bytes = synth_flat_bytes(FPINST04_MAGIC, FPINST04_IN, 32, false, meta, 1);
        let rt = FpinstRuntime::from_bytes(&bytes).expect("load FPINST04");
        assert_eq!(rt.kind(), FpinstKind::Flat(FpinstSchema::V04));
        assert!(!rt.is_causal());
        assert_eq!(rt.root_variant(), None);
        let mut state = rt.new_state();
        let style = style_cond::neutral();
        let inp = [0.1f32; FPINST04_IN];
        let mut out_pose = [0.0f32; FPINST04_POSE_OUT];
        let mut out_aux = [0.0f32; FPINST04_AUX_OUT];
        rt.step_raw(&mut state, &inp, &style, &mut out_pose, &mut out_aux)
            .expect("FPINST04 warmup");
        let guard = MeasureGuard::start();
        for _ in 0..40 {
            rt.step_raw(&mut state, &inp, &style, &mut out_pose, &mut out_aux)
                .expect("FPINST04 step_raw");
            black_box((&out_pose, &out_aux));
        }
        let err = rt.step_causal(
            &mut state,
            &[0.0; KIN_BASE_DIM],
            [0.0, 0.9, 0.0],
            0.84,
            &style,
            1.0 / 60.0,
            &mut out_pose,
            &mut out_aux,
        );
        let (c, b) = guard.finish();
        assert_eq!((c, b), (0, 0), "FPINST04 step_raw allocated");
        assert_eq!(
            err,
            Err(FpinstRuntimeError::NonCausalSchema(FpinstKind::Flat(FpinstSchema::V04)))
        );
    }

    // 2. Flat causal variants FPINST05..08 and FPINST5H..8H (including v1/v2).
    let flat_cases = [
        ("FPINST05", FPINST05_MAGIC, FPINST05_IN, false, meta, FpinstSchema::V05, RootVariant::R0),
        ("FPINST5H", FPINST5H_MAGIC, FPINST05_IN, true, meta, FpinstSchema::V05F16, RootVariant::R0),
        ("FPINST06", FPINST06_MAGIC, FPINST06_IN, false, meta, FpinstSchema::V06, RootVariant::R4),
        ("FPINST6H", FPINST6H_MAGIC, FPINST06_IN, true, meta, FpinstSchema::V06F16, RootVariant::R4),
        ("FPINST07_v1", FPINST07_MAGIC, FPINST07_IN, false, meta, FpinstSchema::V07, RootVariant::V1),
        ("FPINST7H_v2", FPINST7H_MAGIC, FPINST07_IN, true, meta_v2, FpinstSchema::V07F16, RootVariant::V2),
        ("FPINST08", FPINST08_MAGIC, FPINST08_IN, false, meta, FpinstSchema::V08, RootVariant::U20),
        ("FPINST8H", FPINST8H_MAGIC, FPINST08_IN, true, meta, FpinstSchema::V08F16, RootVariant::U20),
    ];
    for (i, (label, magic, in_dim, is_f16, m_json, schema, var)) in flat_cases.into_iter().enumerate() {
        let bytes = synth_flat_bytes(magic, in_dim, 32, is_f16, m_json, 10 + i as u64);
        let rt = FpinstRuntime::from_bytes(&bytes)
            .unwrap_or_else(|e| panic!("load {label} failed: {e}"));
        assert_zero_alloc_causal(label, &rt, FpinstKind::Flat(schema), var);
    }

    // 3. Recurrent GRU variants FPINST09 / FPINST9H.
    for (label, magic, is_f16, schema, seed) in [
        ("FPINST09", FPINST09_MAGIC, false, FpinstGruSchema::V09, 100),
        ("FPINST9H", FPINST9H_MAGIC, true, FpinstGruSchema::V09F16, 101),
    ] {
        let bytes = synth_gru_bytes(magic, FPINST09_IN, 32, 2, is_f16, seed);
        let rt = FpinstRuntime::from_bytes(&bytes)
            .unwrap_or_else(|e| panic!("load {label} failed: {e}"));
        assert_zero_alloc_causal(label, &rt, FpinstKind::Gru(schema), RootVariant::U20);
    }

    // 4. Dual-branch variants FPINST10 / FPINSTAH.
    for (label, magic, is_f16, schema, seed) in [
        ("FPINST10", FPINST10_MAGIC, false, FpinstDualSchema::V10, 200),
        ("FPINSTAH", FPINSTAH_MAGIC, true, FpinstDualSchema::V10F16, 201),
    ] {
        let bytes = synth_dual_bytes(magic, FPINST10_IN, 32, 2, &[96, 32, 32, 132], is_f16, seed);
        let rt = FpinstRuntime::from_bytes(&bytes)
            .unwrap_or_else(|e| panic!("load {label} failed: {e}"));
        assert_zero_alloc_causal(label, &rt, FpinstKind::Dual(schema), RootVariant::U20);
    }

    // 5. Mixed f32 + f16 FpinstEnsemble across all combine modes.
    let e0 = synth_flat_bytes(FPINST08_MAGIC, FPINST08_IN, 32, false, meta, 300);
    let e1 = synth_flat_bytes(FPINST8H_MAGIC, FPINST08_IN, 32, true, meta, 301);
    let e2 = synth_flat_bytes(FPINST8H_MAGIC, FPINST08_IN, 48, true, meta, 302);
    for mode in [
        EnsembleCombineMode::IndepLogit,
        EnsembleCombineMode::ClosedLogit,
        EnsembleCombineMode::ClosedProb,
    ] {
        let rt = FpinstRuntime::from_ensemble_bytes(&[&e0, &e1, &e2], mode)
            .expect("load 3-member ensemble");
        assert_eq!(rt.metadata().ensemble_members, 3);
        assert_zero_alloc_causal(
            &format!("Ensemble-{mode:?}"),
            &rt,
            FpinstKind::Ensemble,
            RootVariant::U20,
        );
    }
}

#[test]
fn fpinst_runtime_rejects_bad_headers_and_mismatched_state_cleanly() {
    assert_eq!(
        FpinstRuntime::from_bytes(b"FPINS").unwrap_err(),
        FpinstRuntimeError::TruncatedHeader
    );
    assert_eq!(
        FpinstRuntime::from_bytes(FPINST03_MAGIC).unwrap_err(),
        FpinstRuntimeError::UnknownMagic(*FPINST03_MAGIC)
    );
    assert_eq!(
        FpinstRuntime::from_bytes(b"BADMAGIC\x01\x00\x00\x00").unwrap_err(),
        FpinstRuntimeError::UnknownMagic(*b"BADMAGIC")
    );

    let flat_bytes = synth_flat_bytes(
        FPINST08_MAGIC,
        FPINST08_IN,
        16,
        false,
        r#"{"phase_contact_aux":true}"#,
        400,
    );
    let gru_bytes = synth_gru_bytes(FPINST09_MAGIC, FPINST09_IN, 16, 1, false, 401);
    let flat_rt = FpinstRuntime::from_bytes(&flat_bytes).expect("flat");
    let gru_rt = FpinstRuntime::from_bytes(&gru_bytes).expect("gru");
    let mut gru_state = gru_rt.new_state();
    let mut out_pose = [0.0f32; FPINST04_POSE_OUT];
    let mut out_aux = [0.0f32; FPINST04_AUX_OUT];

    let mismatch = flat_rt.step_causal(
        &mut gru_state,
        &[0.0; KIN_BASE_DIM],
        [0.0, 0.9, 0.0],
        0.84,
        &style_cond::neutral(),
        1.0 / 60.0,
        &mut out_pose,
        &mut out_aux,
    );
    assert_eq!(
        mismatch,
        Err(FpinstRuntimeError::StateKindMismatch {
            expected: FpinstKind::Flat(FpinstSchema::V08),
            actual: FpinstKind::Gru(FpinstGruSchema::V09),
        })
    );

    let mut short_pose = [0.0f32; 8];
    let short_err = flat_rt.step_raw(
        &mut flat_rt.new_state(),
        &[0.0; FPINST08_IN],
        &style_cond::neutral(),
        &mut short_pose,
        &mut out_aux,
    );
    assert_eq!(
        short_err,
        Err(FpinstRuntimeError::OutputTooShort {
            buffer: "out_pose",
            required: FPINST04_POSE_OUT,
            actual: 8,
        })
    );
}

#[test]
fn fpinst_runtime_smoke_real_ct49_or_ct50_if_present() {
    let candidates = [
        "/Users/xmacbookm5/Projects/_artifacts/foreplay/instinct-ct49/ct49_a_fp10_g1024_m1024_ba_pp_hardc.fpinst10_f16",
        "/Users/xmacbookm5/Projects/_artifacts/foreplay/instinct-ct50/ct50_a_fp10_g1024_m1024_ph340_pcc.fpinst10_f16",
    ];
    let Some(path) = candidates.iter().map(Path::new).find(|p| p.exists()) else {
        eprintln!("skipping real ct49/ct50 smoke test: local artifact absent");
        return;
    };
    let bytes = std::fs::read(path).expect("read real checkpoint");
    let rt = FpinstRuntime::from_bytes(&bytes).expect("parse real checkpoint via FpinstRuntime");
    assert_zero_alloc_causal(
        "real_ct49_or_ct50",
        &rt,
        FpinstKind::Dual(FpinstDualSchema::V10F16),
        RootVariant::U20,
    );
}
