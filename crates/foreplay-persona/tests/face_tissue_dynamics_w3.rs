// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Wave 3 verification suite for `foreplay_persona::face_tissue_dynamics`:
//! Kelvinlets, 2D Cauchy-Green strain (analytical + live `LIFELIKE` Elowen head),
//! viscoelastic cheek/jowl secondary dynamics, and 8-band CIE D65 Beer-Lambert optics.

use std::time::Instant;

use bevy_math::{Vec3, vec3};
use foreplay_people::Expression;
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_persona::face_tissue_dynamics::{
    BiophysicalChromophores, BurleyDiffusionProfile, CORNEA_F0, CORNEA_IOR, CheekJiggleDynamics,
    KelvinletBrush, KelvinletKind, StrainSample, SurfaceStrainSolver, apply_kelvinlets_into,
    cornea_f0, cornea_fresnel_schlick, eval_kelvinlet,
};
use foreplay_persona::people_bridge::{face_rig, shape_space};

fn luma_709(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

// ============================================================================
// 1. 3D Regularized Kelvinlets
// ============================================================================

#[test]
fn kelvinlets_finiteness_decay_linearity_and_nan_safety() {
    let center = vec3(0.03, 1.58, 0.11);
    let force = vec3(0.0, 12.0, 5.0);
    let grab = KelvinletBrush {
        center,
        radius: 0.03,
        shear_modulus: 10_000.0,
        poisson: 0.45,
        kind: KelvinletKind::Grab { force },
    };

    // Finite and aligned with force at r = 0.
    let u0 = eval_kelvinlet(&grab, center);
    assert!(u0.is_finite() && u0.length() > 0.0, "u0={u0:?}");
    assert!(
        u0.normalize().dot(force.normalize()) > 0.9999,
        "u0 should align with force at r=0: {u0:?}"
    );

    // Strictly monotonic decay with radial distance.
    let u_near = eval_kelvinlet(&grab, center + vec3(0.02, 0.0, 0.0));
    let u_mid = eval_kelvinlet(&grab, center + vec3(0.08, 0.0, 0.0));
    let u_far = eval_kelvinlet(&grab, center + vec3(0.30, 0.0, 0.0));
    assert!(u0.length() > u_near.length());
    assert!(u_near.length() > u_mid.length());
    assert!(u_mid.length() > u_far.length());

    // Exact linearity in force.
    let grab2 = KelvinletBrush {
        kind: KelvinletKind::Grab { force: force * 2.5 },
        ..grab
    };
    let p_test = center + vec3(0.015, -0.01, 0.02);
    let u1 = eval_kelvinlet(&grab, p_test);
    let u2 = eval_kelvinlet(&grab2, p_test);
    assert!(
        (u2 - u1 * 2.5).length() < 1e-6,
        "linearity mismatch: u1={u1:?}, u2={u2:?}"
    );

    // Scale pushes radially outward (zero at r = 0), Pinch pulls radially inward (zero at r = 0).
    let scale = KelvinletBrush {
        kind: KelvinletKind::Scale { strength: 5.0 },
        ..grab
    };
    let pinch = KelvinletBrush {
        kind: KelvinletKind::Pinch { strength: 5.0 },
        ..grab
    };
    assert_eq!(eval_kelvinlet(&scale, center), Vec3::ZERO);
    assert_eq!(eval_kelvinlet(&pinch, center), Vec3::ZERO);
    let radial = vec3(0.02, 0.0, 0.0);
    let us = eval_kelvinlet(&scale, center + radial);
    let up = eval_kelvinlet(&pinch, center + radial);
    assert!(us.dot(radial) > 0.0, "scale must push outward: {us:?}");
    assert!(up.dot(radial) < 0.0, "pinch must pull inward: {up:?}");

    // Pinch decays faster than Scale (1/r^4 vs 1/r^2).
    let ratio_near = eval_kelvinlet(&pinch, center + vec3(0.02, 0.0, 0.0)).length()
        / eval_kelvinlet(&scale, center + vec3(0.02, 0.0, 0.0)).length();
    let ratio_far = eval_kelvinlet(&pinch, center + vec3(0.20, 0.0, 0.0)).length()
        / eval_kelvinlet(&scale, center + vec3(0.20, 0.0, 0.0)).length();
    assert!(ratio_far < ratio_near * 0.1, "near={ratio_near}, far={ratio_far}");

    // NaN / Inf / zero-radius safety.
    let bad_brushes = [
        KelvinletBrush {
            center: vec3(f32::NAN, 0.0, 0.0),
            ..grab
        },
        KelvinletBrush {
            radius: 0.0,
            shear_modulus: -5.0,
            poisson: 0.99,
            ..grab
        },
        KelvinletBrush {
            kind: KelvinletKind::Grab {
                force: vec3(f32::INFINITY, 0.0, 0.0),
            },
            ..grab
        },
        KelvinletBrush {
            kind: KelvinletKind::Pinch { strength: f32::NAN },
            ..grab
        },
        KelvinletBrush {
            kind: KelvinletKind::Scale {
                strength: f32::NEG_INFINITY,
            },
            ..grab
        },
    ];
    for b in &bad_brushes {
        let u = eval_kelvinlet(b, p_test);
        assert!(u.is_finite(), "non-finite output for bad brush: {u:?}");
    }
    assert_eq!(eval_kelvinlet(&grab, vec3(f32::NAN, 1.0, 0.0)), Vec3::ZERO);

    // Batch superposition with zero-allocation buffer matches sum of individual brushes.
    let rest = [center, p_test, center + vec3(-0.02, 0.03, 0.01)];
    let mut out = [Vec3::ZERO; 3];
    let brushes = [grab, scale, pinch];
    apply_kelvinlets_into(&brushes, &rest, &mut out);
    for (i, &p) in rest.iter().enumerate() {
        let expected = p
            + eval_kelvinlet(&grab, p)
            + eval_kelvinlet(&scale, p)
            + eval_kelvinlet(&pinch, p);
        assert!((out[i] - expected).length() < 1e-6);
    }
}

// ============================================================================
// 2. Analytical 2D Cauchy-Green Surface Strain + Real LIFELIKE Elowen Head
// ============================================================================

#[test]
fn surface_strain_analytical_rest_isotropic_and_uniaxial() {
    // 2x2 unit quad split into 2 right triangles on the XY plane.
    let rest = vec![
        vec3(0.0, 0.0, 0.0),
        vec3(1.0, 0.0, 0.0),
        vec3(1.0, 1.0, 0.0),
        vec3(0.0, 1.0, 0.0),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    let roi = vec![0, 1, 2, 3];
    let solver = SurfaceStrainSolver::build(&rest, &indices, &roi);
    assert_eq!(solver.roi_vertex_count(), 4);
    assert_eq!(solver.roi_triangle_count(), 2);

    let mut samples = vec![StrainSample::default(); 4];

    // 1) Rest pose: zero compression, zero stretch, eigenvalues == 1.
    solver.solve_into(&rest, &mut samples);
    for s in &samples {
        assert!(s.compression < 1e-6, "rest comp={}", s.compression);
        assert!(s.stretch < 1e-6, "rest stretch={}", s.stretch);
        assert!((s.lambda_min - 1.0).abs() < 1e-5);
        assert!((s.lambda_max - 1.0).abs() < 1e-5);
    }

    // 2) Isotropic 20% compression (scale = 0.8): compression = 0.20, lambda = 0.64.
    let iso: Vec<Vec3> = rest.iter().map(|&p| p * 0.8).collect();
    solver.solve_into(&iso, &mut samples);
    for s in &samples {
        assert!((s.compression - 0.20).abs() < 1e-5, "iso comp={}", s.compression);
        assert!(s.stretch < 1e-6);
        assert!((s.lambda_min - 0.64).abs() < 1e-5);
        assert!((s.lambda_max - 0.64).abs() < 1e-5);
    }

    // 3) Uniaxial X compression by 30% (sx = 0.7, sy = 1.15):
    //    compression = 0.30, stretch = 0.15, ridge_dir perpendicular to X => aligned with +/-Y!
    let uniaxial: Vec<Vec3> = rest
        .iter()
        .map(|&p| vec3(p.x * 0.70, p.y * 1.15, p.z))
        .collect();
    solver.solve_into(&uniaxial, &mut samples);
    for s in &samples {
        assert!(
            (s.compression - 0.30).abs() < 1e-5,
            "uniaxial comp={}",
            s.compression
        );
        assert!(
            (s.stretch - 0.15).abs() < 1e-5,
            "uniaxial stretch={}",
            s.stretch
        );
        assert!(
            s.ridge_dir.y.abs() > 0.999 && s.ridge_dir.x.abs() < 1e-4,
            "ridge_dir must be perpendicular to X compression axis: {:?}",
            s.ridge_dir
        );
    }
}

#[test]
fn surface_strain_on_lifelike_elowen_head_big_smile_and_perf() {
    let space = shape_space();
    let rig = face_rig().expect("face_rig builds on builtin shape_space");
    let cast = cast_member("Elowen").expect("Elowen is in the cast");

    let mut elowen = cast_person(cast).expect("Elowen builds");
    elowen.set_face(&Expression::Neutral.muscles());
    let rest_skin: Vec<Vec3> = elowen.rest_skin().into_iter().map(Vec3::from).collect();

    elowen.set_face(&Expression::BigSmile.muscles());
    let smile_skin: Vec<Vec3> = elowen.rest_skin().into_iter().map(Vec3::from).collect();

    // Build facial ROI from FaceRig's front-of-face weights (> 0.5 for the active face mask).
    let roi_verts: Vec<u32> = rig
        .regions
        .face
        .iter()
        .enumerate()
        .filter_map(|(i, &w)| (w > 0.5).then_some(i as u32))
        .collect();
    assert!(!roi_verts.is_empty(), "facial ROI must be non-empty");

    let solver = SurfaceStrainSolver::build_from_faces(&rest_skin, &space.faces, &roi_verts);
    let roi_v = solver.roi_vertex_count();
    let roi_t = solver.roi_triangle_count();
    assert!(roi_v > 500 && roi_t > 1000, "roi_v={roi_v}, roi_t={roi_t}");

    // Extract anatomical eye_y, brow_y, mouth_y directly from Elowen's rest head.
    let eye_y = {
        let mut sum = 0.0_f32;
        let mut cnt = 0_u32;
        for eye in &rig.eyes {
            for &vi in eye.upper.iter().chain(&eye.lower) {
                sum += rest_skin[vi as usize].y;
                cnt += 1;
            }
        }
        sum / (cnt as f32)
    };
    let mouth_y = {
        let mut sum = 0.0_f32;
        let mut wsum = 0.0_f32;
        for (i, &w) in rig.regions.lips.iter().enumerate() {
            if w > 0.5 {
                sum += rest_skin[i].y * w;
                wsum += w;
            }
        }
        sum / wsum.max(1e-6)
    };
    let brow_y = eye_y + (eye_y - mouth_y) * 0.28;

    let mut samples_rest = vec![StrainSample::default(); roi_v];
    let mut samples_smile = vec![StrainSample::default(); roi_v];

    solver.solve_into(&rest_skin, &mut samples_rest);
    solver.solve_into(&smile_skin, &mut samples_smile);

    let rest_summary =
        solver.summarize_wrinkle_regions(&samples_rest, &rest_skin, eye_y, brow_y, mouth_y);
    let smile_summary =
        solver.summarize_wrinkle_regions(&samples_smile, &rest_skin, eye_y, brow_y, mouth_y);

    // Performance benchmark: warm up then measure minimum of 5 batches of 50 solves
    // (robust to OS scheduling jitter while verifying true zero-alloc steady-state latency).
    for _ in 0..20 {
        solver.solve_into(&smile_skin, &mut samples_smile);
    }
    let mut best_us = f64::INFINITY;
    for _ in 0..5 {
        let iters = 50;
        let t0 = Instant::now();
        for _ in 0..iters {
            solver.solve_into(&smile_skin, &mut samples_smile);
        }
        let batch_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
        if batch_us < best_us {
            best_us = batch_us;
        }
    }
    let avg_us = best_us;

    println!(
        "[S2 Elowen Strain] roi_verts={roi_v}, roi_tris={roi_t}, solve_into={avg_us:.1} us | rest_smile_fold={:.4} -> BigSmile smile_fold={:.4} (delta={:+.4}), squint={:.4}",
        rest_summary.smile_fold,
        smile_summary.smile_fold,
        smile_summary.smile_fold - rest_summary.smile_fold,
        smile_summary.squint
    );

    assert!(
        rest_summary.smile_fold < 1e-4,
        "rest smile_fold should be ~0: {:?}",
        rest_summary
    );
    assert!(
        smile_summary.smile_fold > rest_summary.smile_fold + 0.05,
        "BigSmile must increase smile_fold significantly: rest={rest_summary:?}, smile={smile_summary:?}"
    );
    assert!(
        (0.0..=1.0).contains(&smile_summary.smile_fold)
            && (0.0..=1.0).contains(&smile_summary.brow_raise)
            && (0.0..=1.0).contains(&smile_summary.frown)
            && (0.0..=1.0).contains(&smile_summary.squint),
        "wrinkle summary out of 0..=1 bounds: {smile_summary:?}"
    );
    assert!(
        avg_us < 250.0,
        "solve_into exceeded 250 us budget on Elowen facial ROI: {avg_us:.1} us"
    );
}

// ============================================================================
// 3. Viscoelastic Cheek & Jowl Secondary Dynamics
// ============================================================================

#[test]
fn cheek_jiggle_recoil_decay_clamp_and_elowen_kelvinlets() {
    let mut dyn_rig = CheekJiggleDynamics::new(1.0);
    assert_eq!(dyn_rig.offsets(), (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO));

    // Sudden head turn + fast jaw drop + bilateral smile impulse.
    for _ in 0..4 {
        dyn_rig.step(1.0 / 60.0, vec3(6.0, -2.0, 1.0), 4.0, [2.0, 2.0]);
    }
    let (dl_peak, dr_peak, dj_peak) = dyn_rig.offsets();
    assert!(dl_peak.length() > 1e-4, "left cheek should recoil: {dl_peak:?}");
    assert!(dr_peak.length() > 1e-4, "right cheek should recoil: {dr_peak:?}");
    assert!(dj_peak.length() > 1e-4, "jowl should recoil: {dj_peak:?}");
    // Inertial lag opposes +X head acceleration.
    assert!(dl_peak.x < 0.0 && dj_peak.x < 0.0, "dl={dl_peak:?}, dj={dj_peak:?}");

    // Free damped decay over 1.2 seconds settles cleanly back toward zero.
    for _ in 0..72 {
        dyn_rig.step(1.0 / 60.0, Vec3::ZERO, 0.0, [0.0, 0.0]);
    }
    let (dl_end, dr_end, dj_end) = dyn_rig.offsets();
    assert!(dl_end.length() < dl_peak.length() * 0.05, "dl did not decay: {dl_end:?}");
    assert!(dr_end.length() < dr_peak.length() * 0.05, "dr did not decay: {dr_end:?}");
    assert!(dj_end.length() < dj_peak.length() * 0.05, "dj did not decay: {dj_end:?}");

    // Extreme acceleration & large dt remain strictly clamped to max_disp_m and finite.
    let mut extreme = CheekJiggleDynamics::new(1.0);
    extreme.step(0.25, vec3(1e6, -1e6, 1e6), 1e5, [1e5, -1e5]);
    let (el, er, ej) = extreme.offsets();
    for v in [el, er, ej] {
        assert!(v.is_finite());
        assert!(
            v.length() <= extreme.max_disp_m + 1e-5,
            "exceeded max_disp_m ({}): {}",
            extreme.max_disp_m,
            v.length()
        );
    }

    // Apply live cheek/jowl Kelvinlets onto Elowen's real posed head vertices.
    let cast = cast_member("Elowen").expect("Elowen is in the cast");
    let mut elowen = cast_person(cast).expect("Elowen builds");
    elowen.set_face(&Expression::BigSmile.muscles());
    let posed: Vec<Vec3> = elowen.rest_skin().into_iter().map(Vec3::from).collect();

    let mut active = CheekJiggleDynamics::new(1.0);
    active.step(1.0 / 30.0, vec3(4.0, -3.0, 0.5), 3.5, [1.5, 1.5]);
    let (off_l, off_r, off_j) = active.offsets();

    // Locate anatomical cheek_l, cheek_r, jowl anchors on Elowen's head.
    let rig = face_rig().expect("face_rig");
    let mut cheek_l_sum = Vec3::ZERO;
    let mut cheek_l_w = 0.0_f32;
    let mut cheek_r_sum = Vec3::ZERO;
    let mut cheek_r_w = 0.0_f32;
    let mut jowl_sum = Vec3::ZERO;
    let mut jowl_w = 0.0_f32;
    for (i, &p) in posed.iter().enumerate() {
        let cw = rig.regions.cheeks[i];
        if cw > 0.4 {
            if p.x >= 0.0 {
                cheek_l_sum += p * cw;
                cheek_l_w += cw;
            } else {
                cheek_r_sum += p * cw;
                cheek_r_w += cw;
            }
        }
        let bw = rig.regions.beard[i];
        if bw > 0.4 && p.x.abs() < 0.03 {
            jowl_sum += p * bw;
            jowl_w += bw;
        }
    }
    let anchor_l = cheek_l_sum / cheek_l_w.max(1e-6);
    let anchor_r = cheek_r_sum / cheek_r_w.max(1e-6);
    let anchor_j = jowl_sum / jowl_w.max(1e-6);

    let brushes = active.to_head_kelvinlets(anchor_l, anchor_r, anchor_j);
    // Exact center calibration check: eval_kelvinlet(&brush, brush.center) == offset.
    assert!((eval_kelvinlet(&brushes[0], anchor_l) - off_l).length() < 1e-6);
    assert!((eval_kelvinlet(&brushes[1], anchor_r) - off_r).length() < 1e-6);
    assert!((eval_kelvinlet(&brushes[2], anchor_j) - off_j).length() < 1e-6);

    let mut displaced = vec![Vec3::ZERO; posed.len()];
    apply_kelvinlets_into(&brushes, &posed, &mut displaced);
    let max_delta = posed
        .iter()
        .zip(&displaced)
        .map(|(&a, &b)| {
            assert!(b.is_finite());
            (b - a).length()
        })
        .fold(0.0_f32, f32::max);
    assert!(
        max_delta > 1e-4 && max_delta < 0.02,
        "unexpected Elowen Kelvinlet recoil displacement: {max_delta}"
    );
}

// ============================================================================
// 4. 8-Band Beer-Lambert Chromophores, Burley SSS & Cornea Fresnel
// ============================================================================

#[test]
fn biophysical_chromophores_fitzpatrick_vitals_burley_cornea_and_face_params() {
    // 1) Fitzpatrick I–VI strictly monotonic decreasing luminance.
    let mut lumas = [0.0_f32; 6];
    for i in 0..6 {
        let c = BiophysicalChromophores::fitzpatrick((i + 1) as u8);
        let rgb = c.evaluate_skin_rgb();
        assert!(rgb.iter().all(|v| v.is_finite() && (0.01..=0.98).contains(v)));
        lumas[i] = luma_709(rgb);
    }
    println!(
        "[S2 Fitzpatrick I-VI Y709] I={:.4}, II={:.4}, III={:.4}, IV={:.4}, V={:.4}, VI={:.4}",
        lumas[0], lumas[1], lumas[2], lumas[3], lumas[4], lumas[5]
    );
    for w in lumas.windows(2) {
        assert!(
            w[0] > w[1],
            "Fitzpatrick luminance must decrease monotonically: {lumas:?}"
        );
    }

    // 2) Flush raises R/G ratio; hypoxia (low SpO2) shifts cooler (lower R/B).
    let base = BiophysicalChromophores::fitzpatrick(2);
    let base_rgb = base.evaluate_skin_rgb();
    let flushed = base.modulate_from_vitals(0.85, 0.97, 0.25);
    let flushed_rgb = flushed.evaluate_skin_rgb();
    assert!(
        flushed_rgb[0] / flushed_rgb[1] > base_rgb[0] / base_rgb[1],
        "flush must raise R/G: base={base_rgb:?}, flushed={flushed_rgb:?}"
    );
    assert!(flushed.water_sheen > base.water_sheen);

    let hypoxic = base.modulate_from_vitals(0.25, 0.65, 0.0);
    let hypoxic_rgb = hypoxic.evaluate_skin_rgb();
    assert!(
        hypoxic_rgb[0] / hypoxic_rgb[2] < base_rgb[0] / base_rgb[2],
        "hypoxia must shift cooler (lower R/B): base={base_rgb:?}, hypoxic={hypoxic_rgb:?}"
    );

    // 3) Burley diffusion profile: R > G > B mean free path and radial reflectance tail.
    let burley = BurleyDiffusionProfile::from_chromophores(&base);
    assert!(burley.mfp_m[0] > burley.mfp_m[1] && burley.mfp_m[1] > burley.mfp_m[2]);
    let r_mid = burley.eval_rgb(0.002);
    assert!(
        r_mid[0] > r_mid[1] && r_mid[1] > r_mid[2],
        "Burley R(2mm) must satisfy R > G > B: {r_mid:?}"
    );
    let r_zero = burley.eval_rgb(0.0);
    assert!(r_zero.iter().all(|v| v.is_finite() && *v >= 0.0));
    let wrap_backlit = burley.subsurface_wrap_rgb(-0.4, 0.1);
    assert!(
        wrap_backlit[0] > wrap_backlit[1] && wrap_backlit[1] > wrap_backlit[2],
        "backlit thin tissue should glow crimson R > G > B: {wrap_backlit:?}"
    );

    // 4) Cornea Fresnel exact bounds (IOR = 1.336 => F0 ≈ 0.02069..=1.0).
    let expected_f0 = ((1.336_f32 - 1.0) / (1.336 + 1.0)).powi(2);
    assert!((CORNEA_IOR - 1.336).abs() < 1e-6);
    assert!((CORNEA_F0 - expected_f0).abs() < 1e-7);
    assert!((CORNEA_F0 - 0.02069).abs() < 1e-5, "CORNEA_F0={CORNEA_F0}");
    assert_eq!(cornea_f0(), CORNEA_F0);
    let f_normal = cornea_fresnel_schlick(1.0);
    let f_grazing = cornea_fresnel_schlick(0.0);
    let f_mid = cornea_fresnel_schlick(0.5);
    assert!((f_normal - expected_f0).abs() < 1e-7, "f_normal={f_normal}");
    assert!((f_grazing - 1.0).abs() < 1e-6, "f_grazing={f_grazing}");
    assert!(f_normal < f_mid && f_mid < f_grazing);
    assert!((cornea_fresnel_schlick(f32::NAN) - CORNEA_F0).abs() < 1e-7);

    // 5) Persona FaceParams integration: zero drift on round-trip & valid bounds on Elowen.
    let mut elowen_params = cast_member("Elowen").expect("Elowen is in the cast").params();
    let orig_mel = elowen_params.melanin;
    let orig_flush = elowen_params.flush;
    let elowen_bio = BiophysicalChromophores::from_persona_melanin(orig_mel, orig_flush);
    elowen_bio.apply_to_face_params(&mut elowen_params);
    assert!(
        (elowen_params.melanin - orig_mel).abs() < 1e-5,
        "melanin drift: {orig_mel} -> {}",
        elowen_params.melanin
    );
    assert!(
        (elowen_params.flush - orig_flush).abs() < 1e-5,
        "flush drift: {orig_flush} -> {}",
        elowen_params.flush
    );

    // Vitals flush raises FaceParams::flush while keeping FaceParams valid & finite.
    let exerted = elowen_bio.modulate_from_vitals(0.7, 0.97, 0.5);
    exerted.apply_to_face_params(&mut elowen_params);
    assert!(elowen_params.melanin.is_finite() && (0.0..=1.0).contains(&elowen_params.melanin));
    assert!(elowen_params.flush.is_finite() && (0.0..=1.0).contains(&elowen_params.flush));
    assert!(elowen_params.flush >= orig_flush);
}
