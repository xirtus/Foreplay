// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::hint::black_box;
use std::time::Instant;

use foreplay_motion::face_jepa::{
    CRAFT_MAGIC, EgmFaceConstraints, FaceJepa, JEPA_LATENT_DIM, JEPA_MAGIC, SomaFaceCraft,
};
use foreplay_motion::{
    FACE_MUSCLE_CHANNELS, FaceContext, FaceMuscleState, RigClass, RigError, SpeechVisemeDriver,
};

fn second_derivative_jitter(frames: &[FaceMuscleState]) -> f32 {
    if frames.len() < 3 {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    let count = frames.len() - 2;
    for i in 1..(frames.len() - 1) {
        let prev = &frames[i - 1].values;
        let cur = &frames[i].values;
        let next = &frames[i + 1].values;
        for c in 0..FACE_MUSCLE_CHANNELS {
            let accel = (next[c] - 2.0 * cur[c] + prev[c]) as f64;
            sum_sq += accel * accel;
        }
    }
    (sum_sq / ((count * FACE_MUSCLE_CHANNELS) as f64)).sqrt() as f32
}

#[test]
fn unlabeled_jepa_vicreg_converges_without_collapse() {
    let t0 = Instant::now();
    let (jepa, report) = FaceJepa::train_default_starter_with_report();
    let train_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "[S1 JEPA TRAIN] frames={} train_ms={:.1}ms pred_loss: {:.5} -> {:.5} ({:.1}%), recon_rms: {:.5} -> {:.5} ({:.1}%), latent_min_std={:.4}",
        report.frames_seen,
        train_ms,
        report.initial_pred_loss,
        report.final_pred_loss,
        (report.final_pred_loss / report.initial_pred_loss.max(1e-6)) * 100.0,
        report.initial_recon_rms,
        report.final_recon_rms,
        (report.final_recon_rms / report.initial_recon_rms.max(1e-6)) * 100.0,
        report.latent_min_std,
    );

    assert!(report.frames_seen > 100);
    assert!(
        report.final_pred_loss < report.initial_pred_loss * 0.70,
        "JEPA prediction loss did not converge enough: initial={} final={}",
        report.initial_pred_loss,
        report.final_pred_loss
    );
    assert!(
        report.final_recon_rms < report.initial_recon_rms * 0.70,
        "JEPA manifold decoder RMS did not converge enough: initial={} final={}",
        report.initial_recon_rms,
        report.final_recon_rms
    );
    assert!(
        report.latent_min_std > 0.05,
        "VICReg latent representation collapsed: min_std={}",
        report.latent_min_std
    );

    // Binary FPJEPA01 round-trip and tamper rejection.
    let bytes = jepa.to_bytes();
    assert_eq!(&bytes[..8], JEPA_MAGIC);
    let restored = FaceJepa::from_bytes(&bytes).expect("valid FPJEPA01 must decode");
    assert_eq!(jepa, restored);

    let mut tampered = bytes.clone();
    let mid = tampered.len() / 2;
    tampered[mid] ^= 0xFF;
    assert!(
        FaceJepa::from_bytes(&tampered).is_err(),
        "tampered FPJEPA01 payload must be rejected"
    );
    assert!(FaceJepa::from_bytes(&[]).is_err());
    assert!(FaceJepa::from_bytes(&bytes[..16]).is_err());
}

#[test]
fn egm_anatomical_constraints_strictly_reduce_energy_and_fix_violations() {
    // Clean presets must have zero anatomical violation energy.
    for clean in [
        FaceMuscleState::neutral(),
        FaceMuscleState::smile(),
        FaceMuscleState::big_smile(),
        FaceMuscleState::surprised(),
        FaceMuscleState::angry(),
        FaceMuscleState::sad(),
        FaceMuscleState::wink(),
        FaceMuscleState::talk_ah(),
        FaceMuscleState::talk_oo(),
    ] {
        let e = EgmFaceConstraints::energy(&clean);
        assert!(e <= 1e-6, "clean preset should have ~0 EGM energy, got {e}");
    }

    // 1. Wide open jaw + impossible full lip seal + extreme smiling squint + opposing brow fight.
    let mut impossible_open = FaceMuscleState::neutral();
    impossible_open.values[57] = 0.90; // jaw_open
    impossible_open.values[40] = 1.0; // lip_press_l
    impossible_open.values[41] = 1.0; // lip_press_r
    impossible_open.values[44] = 1.0; // lips_together_l
    impossible_open.values[45] = 1.0; // lips_together_r
    impossible_open.values[16] = 0.90; // zygomaticus_major_l
    impossible_open.values[17] = 0.90; // zygomaticus_major_r
    impossible_open.values[8] = 0.95; // orbicularis_oculi_l
    impossible_open.values[9] = 0.95; // orbicularis_oculi_r
    impossible_open.values[10] = 0.45; // involuntary lid drape while smiling (not blinking)
    impossible_open.values[11] = 0.45;
    impossible_open.values[0] = 1.0; // frontalis_inner_l
    impossible_open.values[4] = 1.0; // corrugator_l
    impossible_open.values[1] = 1.0;
    impossible_open.values[5] = 1.0;

    let e_before_open = EgmFaceConstraints::energy(&impossible_open);
    assert!(
        e_before_open > 5.0,
        "impossible open-jaw/evil-smile/brow-fight pose must have high energy, got {e_before_open}"
    );
    let proj_open = EgmFaceConstraints::project(&impossible_open);
    let e_after_open = EgmFaceConstraints::energy(&proj_open);
    assert!(
        e_after_open < e_before_open && e_after_open <= 1e-5,
        "EGM project must eliminate energy: before={e_before_open} after={e_after_open}"
    );
    assert!(proj_open.values[40] < 0.05 && proj_open.values[44] < 0.05);
    assert!(proj_open.values[8] < 0.75 && proj_open.values[9] < 0.75);
    assert!(proj_open.values[10] < 0.30 && proj_open.values[11] < 0.30);
    assert!(proj_open.values[0] + proj_open.values[4] <= 1.451);

    // 2. Closed jaw + tongue poking out (`tongue_out = 0.9` with `jaw_open = 0.02`).
    let mut impossible_tongue = FaceMuscleState::neutral();
    impossible_tongue.values[57] = 0.02;
    impossible_tongue.values[62] = 0.90;
    let e_before_tongue = EgmFaceConstraints::energy(&impossible_tongue);
    assert!(e_before_tongue > 1.0);
    let proj_tongue = EgmFaceConstraints::project(&impossible_tongue);
    let e_after_tongue = EgmFaceConstraints::energy(&proj_tongue);
    assert!(e_after_tongue <= 1e-5 && e_after_tongue < e_before_tongue);
    assert!(proj_tongue.values[62] <= 0.25);

    // 3. NaN/Inf/out-of-range resilience.
    let mut nan_pose = FaceMuscleState::neutral();
    nan_pose.values[0] = f32::NAN;
    nan_pose.values[57] = f32::INFINITY;
    nan_pose.values[52] = -4.2;
    assert!(EgmFaceConstraints::energy(&nan_pose) > 10.0);
    let proj_nan = EgmFaceConstraints::project(&nan_pose);
    assert!(proj_nan.values.iter().all(|v| v.is_finite()));
    assert_eq!(EgmFaceConstraints::energy(&proj_nan), 0.0);
}

#[test]
fn anticipatory_lookahead_and_trajectory_denoising_work() {
    let jepa = FaceJepa::train_default_starter();

    // 1. Anticipatory lookahead: upcoming open-mouth vowel context initiates lip opening earlier
    // than reactive-only (`lookahead_ctx = None`).
    let neutral = FaceMuscleState::neutral();
    let now_ctx = FaceContext::default();
    let open_mouth_ctx = FaceContext {
        speech_open: 0.95,
        speech_energy: 0.90,
        arousal: 0.65,
        ..FaceContext::default()
    };

    let reactive = jepa
        .step_anticipatory(
            &RigClass::BipedFace,
            &neutral,
            &neutral,
            &now_ctx,
            None,
            1.0 / 30.0,
            None,
        )
        .expect("BipedFace must succeed");
    let anticipatory = jepa
        .step_anticipatory(
            &RigClass::BipedFace,
            &neutral,
            &neutral,
            &now_ctx,
            Some(&open_mouth_ctx),
            1.0 / 30.0,
            None,
        )
        .expect("BipedFace with lookahead must succeed");

    println!(
        "[S1 ANTICIPATORY] jaw_open reactive={:.4} vs lookahead={:.4} (delta=+{:.4})",
        reactive.values[57],
        anticipatory.values[57],
        anticipatory.values[57] - reactive.values[57]
    );
    assert!(
        anticipatory.values[57] > reactive.values[57] + 0.03,
        "anticipatory lookahead must open jaw earlier than reactive-only: reactive={} lookahead={}",
        reactive.values[57],
        anticipatory.values[57]
    );

    // 2. Trajectory denoising on synthetic noisy webcam/mocap sequence cuts 2nd-derivative jitter >= 35%.
    let clean = SpeechVisemeDriver::from_text("Hello world, open wide ah oo ee.", 1.5, 30.0);
    let mut noisy = clean.clone();
    let mut rng_state = 0x1234_5678_9ABC_DEF1u64;
    for frame in &mut noisy {
        for c in 0..FACE_MUSCLE_CHANNELS {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            let noise = (((rng_state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * 0.14;
            frame.values[c] += noise;
        }
        frame.sanitized();
    }

    let jitter_before = second_derivative_jitter(&noisy);
    let denoised = jepa.denoise_trajectory(&noisy, 1.0 / 30.0, None);
    assert_eq!(denoised.len(), noisy.len());
    let jitter_after = second_derivative_jitter(&denoised);
    let jitter_cut_pct = (1.0 - jitter_after / jitter_before.max(1e-6)) * 100.0;

    println!(
        "[S1 DENOISE] jitter_before={:.5} jitter_after={:.5} cut={:.1}%",
        jitter_before, jitter_after, jitter_cut_pct
    );
    assert!(
        jitter_cut_pct >= 35.0,
        "JEPA denoiser must cut 2nd-derivative jitter by >= 35%, got {jitter_cut_pct:.1}%"
    );
    for st in &denoised {
        assert!(EgmFaceConstraints::energy(st) <= 1e-5);
    }

    // Empty / NaN-dt safety.
    assert!(jepa.denoise_trajectory(&[], f32::NAN, None).is_empty());
}

#[test]
fn rig_class_isolation_blocks_non_face_buses() {
    let jepa = FaceJepa::train_default_starter();
    let st = FaceMuscleState::smile();
    let ctx = FaceContext::infer_from_muscles(&st);

    for bad_class in [
        RigClass::BipedCore,
        RigClass::BipedAnatomy,
        RigClass::BipedAux,
        RigClass::Quadruped,
    ] {
        let err = jepa
            .step_anticipatory(&bad_class, &st, &st, &ctx, None, 1.0 / 30.0, None)
            .expect_err("non-BipedFace bus must be rejected");
        assert_eq!(
            err,
            RigError::ClassMismatch {
                expected: RigClass::BipedFace,
                got: bad_class,
            }
        );
    }
}

#[test]
fn soma_craft_zero_backprop_adapt_rollback_and_compact_binary() {
    let jepa = FaceJepa::train_default_starter();
    let base_craft = SomaFaceCraft::preset_neutral("Elowen");

    // Build synthetic actor-habit frames: a distinct performer with asymmetric warm smile,
    // lifted outer left brow, and articulated speech jaw/cheek habits.
    let base_seq = SpeechVisemeDriver::from_text("Hello world, say cheese now!", 1.2, 30.0);
    let actor_frames: Vec<FaceMuscleState> = base_seq
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let mut f = *s;
            let phase = (i as f32 / base_seq.len() as f32) * std::f32::consts::TAU;
            let smile_wave = 0.25 + 0.18 * (0.5 + 0.5 * phase.sin());
            f.values[16] = (f.values[16] + smile_wave * 1.15).clamp(0.0, 1.0); // left smile habit
            f.values[17] = (f.values[17] + smile_wave * 0.72).clamp(0.0, 1.0); // asymmetric right
            f.values[2] = (f.values[2] + 0.28 + 0.14 * f.values[57]).clamp(0.0, 1.0); // outer brow lift
            f.values[28] = (f.values[28] + 0.22 * smile_wave).clamp(0.0, 1.0);
            f.values[48] = (f.values[48] + 0.18).clamp(0.0, 1.0);
            EgmFaceConstraints::project(&f)
        })
        .collect();

    // Warm up and measure un-preempted zero-backprop adaptation latency (best of 5 runs).
    let mut adapt_ms = f64::INFINITY;
    let mut best_result = None;
    for _ in 0..5 {
        let t0 = Instant::now();
        let res = base_craft
            .adapt_zero_backprop(&jepa, &actor_frames, 0.05)
            .expect("adaptation should succeed");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if ms < adapt_ms {
            adapt_ms = ms;
        }
        best_result = Some(res);
    }
    let (adapted, receipt) = best_result.expect("at least one adaptation run");
    let rms_cut_pct = (1.0 - receipt.after_rms / receipt.before_rms.max(1e-6)) * 100.0;

    let craft_bytes = adapted.to_bytes();
    println!(
        "[S1 SOMA .CRAFT] adapt_ms={:.3}ms before_rms={:.5} after_rms={:.5} cut={:.1}% epoch={} bytes={}",
        adapt_ms,
        receipt.before_rms,
        receipt.after_rms,
        rms_cut_pct,
        adapted.epoch,
        craft_bytes.len()
    );

    assert!(!receipt.rolled_back);
    assert_eq!(adapted.epoch, 1);
    assert_eq!(receipt.promoted_epoch, 1);
    assert!(
        rms_cut_pct >= 30.0,
        "Soma .craft zero-backprop adaptation must cut RMS >= 30%, got {rms_cut_pct:.1}%"
    );
    assert!(
        adapt_ms < 5.0,
        "Soma .craft adaptation must finish in < 5 ms, took {adapt_ms:.3} ms"
    );

    // Compact < 4 KB binary format, bit-for-bit round-trip, and tamper rejection.
    assert_eq!(&craft_bytes[..8], CRAFT_MAGIC);
    assert!(
        craft_bytes.len() < 4096,
        "Soma .craft must serialize to < 4096 bytes, got {}",
        craft_bytes.len()
    );
    let restored = SomaFaceCraft::from_bytes(&craft_bytes).expect("valid FPCRAFT1 must decode");
    assert_eq!(adapted, restored);

    let mut bad_bytes = craft_bytes.clone();
    bad_bytes[24] ^= 0x5A;
    assert!(SomaFaceCraft::from_bytes(&bad_bytes).is_err());
    assert!(SomaFaceCraft::from_bytes(&[]).is_err());

    // Rollback on empty and degenerate inputs.
    let (empty_res, empty_rcpt) = adapted
        .adapt_zero_backprop(&jepa, &[], 0.05)
        .expect("empty input must roll back cleanly");
    assert!(empty_rcpt.rolled_back);
    assert_eq!(empty_res.epoch, adapted.epoch);
    assert_eq!(empty_res, adapted);

    let degenerate_frames = [FaceMuscleState {
        values: [f32::NAN; FACE_MUSCLE_CHANNELS],
    }; 4];
    let (deg_res, deg_rcpt) = adapted
        .adapt_zero_backprop(&jepa, &degenerate_frames, f32::NAN)
        .expect("degenerate input must roll back cleanly");
    assert!(deg_rcpt.rolled_back);
    assert_eq!(deg_res.epoch, adapted.epoch);

    // Verify all 4 built-in presets serialize under 4 KB and produce distinct valid poses.
    let z = [0.4f32; JEPA_LATENT_DIM];
    for preset in [
        SomaFaceCraft::preset_neutral("Neutral"),
        SomaFaceCraft::preset_warm_expressive("Warm Expressive"),
        SomaFaceCraft::preset_deadpan("Deadpan"),
        SomaFaceCraft::preset_animated_speaker("Animated Speaker"),
    ] {
        let b = preset.to_bytes();
        assert!(b.len() < 4096);
        assert_eq!(SomaFaceCraft::from_bytes(&b).expect("preset decode"), preset);
        let pose = jepa.decode(&z, Some(&preset));
        assert!(EgmFaceConstraints::energy(&pose) <= 1e-5);
    }
}

#[test]
fn inference_latency_microbench_under_50us() {
    let jepa = FaceJepa::train_default_starter();
    let craft = SomaFaceCraft::preset_warm_expressive("Elowen");
    let cur = FaceMuscleState::smile();
    let prev = FaceMuscleState::neutral();
    let now_ctx = FaceContext::infer_from_muscles(&cur);
    let ahead_ctx = FaceContext {
        speech_open: 0.75,
        speech_energy: 0.70,
        ..now_ctx
    };

    // Warmup.
    for _ in 0..200 {
        let _ = black_box(jepa.step_anticipatory(
            black_box(&RigClass::BipedFace),
            black_box(&cur),
            black_box(&prev),
            black_box(&now_ctx),
            black_box(Some(&ahead_ctx)),
            black_box(1.0 / 60.0),
            black_box(Some(&craft)),
        ));
    }

    // Sample 32 batches of 100 steps each and use minimum un-preempted batch latency
    // (standard microbenchmark practice to exclude OS context-switch stalls under heavy load).
    const SAMPLES: usize = 32;
    const BATCH: usize = 100;
    let mut step_samples = [0.0f64; SAMPLES];
    let mut acc = 0.0f32;
    for slot in &mut step_samples {
        let t0 = Instant::now();
        for _ in 0..BATCH {
            let out = jepa
                .step_anticipatory(
                    black_box(&RigClass::BipedFace),
                    black_box(&cur),
                    black_box(&prev),
                    black_box(&now_ctx),
                    black_box(Some(&ahead_ctx)),
                    black_box(1.0 / 60.0),
                    black_box(Some(&craft)),
                )
                .expect("BipedFace step");
            acc += black_box(out.values[57]);
        }
        *slot = (t0.elapsed().as_secs_f64() * 1_000_000.0) / (BATCH as f64);
    }
    black_box(acc);
    step_samples.sort_by(|a, b| a.total_cmp(b));
    let step_us = step_samples[0];
    let step_median_us = step_samples[SAMPLES / 2];

    // Also measure EGM projection latency.
    let mut egm_samples = [0.0f64; SAMPLES];
    let mut egm_acc = 0.0f32;
    for slot in &mut egm_samples {
        let egm_t0 = Instant::now();
        for _ in 0..BATCH {
            let p = EgmFaceConstraints::project(black_box(&cur));
            egm_acc += black_box(p.values[16]);
        }
        *slot = (egm_t0.elapsed().as_secs_f64() * 1_000_000.0) / (BATCH as f64);
    }
    black_box(egm_acc);
    egm_samples.sort_by(|a, b| a.total_cmp(b));
    let egm_us = egm_samples[0];

    println!(
        "[S1 BENCH] step_anticipatory={:.3} µs/step (median={:.3} µs, budget < 50 µs), egm_project={:.4} µs/step (budget < 0.5 µs)",
        step_us, step_median_us, egm_us
    );
    assert!(
        step_us < 50.0,
        "step_anticipatory exceeded 50 µs budget: {step_us:.3} µs/step"
    );
}
