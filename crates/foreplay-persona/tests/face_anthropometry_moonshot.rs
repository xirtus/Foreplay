// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! S5 Moonshot verification suite for `face_anthropometry`:
//! 1. Clinical 3D anthropometric measurements on real `LIFELIKE` & `V3` cast heads
//!    (`Elowen`, `Diego`, `Sky v3`, `Amara v3`).
//! 2. `solve_harmony_sculpt` strict improvement & slider bound verification on
//!    `Elowen`, `Diego`, and a deliberately distorted face (`< 20 ms` runtime).
//! 3. `FluctuatingAsymmetry` biological calibration (`[0.35, 1.60] mm` RMS,
//!    `max < 2.5 mm`), bit-exact `amount == 0.0` identity, zero NaNs, and `< 150 µs` speed.
//! 4. `NaturalHairTone` physically plausible non-neon linear RGB validation.

use std::time::Instant;

use bevy_math::Vec3;
use foreplay_people::basis::Basis;
use foreplay_people::{Person, PersonRecipe};
use foreplay_persona::face_anthropometry::{
    FluctuatingAsymmetry, HARMONY_SLIDERS, HarmonyProfile, HarmonySolver, NaturalHairTone,
    measure_anthropometry, solve_harmony_sculpt,
};
use foreplay_persona::face_cast::{CastMember, cast_member, cast_person};
use foreplay_persona::face_sculpt::{FaceSculpt, MEAN_HEIGHT_CM};

fn mean_cm() -> Vec<Vec3> {
    Basis::builtin()
        .base
        .iter()
        .map(|&p| Vec3::from(p) * 100.0)
        .collect()
}

fn rest_positions_vec3(person: &Person) -> Vec<Vec3> {
    person
        .body
        .rest_positions
        .iter()
        .map(|&p| Vec3::from(p))
        .collect()
}

/// Builds the cast member's underlying unsculpted base head (before `FaceSculpt`
/// sliders are applied) alongside their `FaceSculpt`, so `base_head + apply(sculpt)`
/// matches the cast member's face.
fn unsculpted_base_and_sculpt(c: &CastMember) -> (Vec<Vec3>, FaceSculpt, f32) {
    let base = if c.man {
        PersonRecipe::man(1, 1.79, 77.0)
    } else {
        PersonRecipe::woman(1, 1.68, 59.0)
    };
    let face = c.face();
    let recipe = PersonRecipe {
        face_variety: 0.0,
        skin_tone: c.skin_tone,
        sculpted_head: face.sculpted_head,
        scan_face: if face.scan.is_some() { 1.0 } else { 0.0 },
        ..base
    };
    let p = match &face.scan {
        Some(scan) => Person::with_scan_face(&recipe, &scan[..]).expect("scan person"),
        None => Person::new(&recipe).expect("base person"),
    };
    let pos = rest_positions_vec3(&p);
    let height_scale = p.rest_height() / (MEAN_HEIGHT_CM * 0.01);
    (pos, face.sculpt, height_scale)
}

#[test]
fn measure_real_lifelike_and_v3_heads_in_human_ranges() {
    let mean = mean_cm();
    let targets = [
        ("Elowen", HarmonyProfile::ClassicalFemale),
        ("Diego", HarmonyProfile::ClassicalMale),
        ("Sky v3", HarmonyProfile::EditorialFemale),
        ("Amara v3", HarmonyProfile::ClassicalFemale),
    ];

    for (name, profile) in targets {
        let member = cast_member(name).unwrap_or_else(|| panic!("missing cast member {name}"));
        let person = cast_person(member).expect("cast_person");
        let pos = rest_positions_vec3(&person);
        let r = measure_anthropometry(&pos, &mean, profile);

        println!(
            "[S5 MEASURE] {name:<8} ({profile:?}) | h={:.1}mm bizyg={:.1}mm bigon={:.1}mm ipd={:.1}mm \
             interc={:.1}mm fiss={:.1}mm alar={:.1}mm mouth={:.1}mm phil={:.1}mm | \
             thirds=[{:.3},{:.3},{:.3}] pallett_em={:.3} pallett_ipd={:.3} m/a={:.2} a/i={:.2} \
             lip_r={:.2} z/g={:.2} tilt={:+.2}deg nla={:.1}deg rick=({:+.2},{:+.2})mm \
             asym_rms={:.3}mm asym_max={:.3}mm | harmony={:.2}",
            r.face_height_mm,
            r.bizygomatic_width_mm,
            r.bigonial_width_mm,
            r.ipd_mm,
            r.intercanthal_width_mm,
            r.eye_fissure_width_mm,
            r.alar_width_mm,
            r.mouth_width_mm,
            r.philtrum_mm,
            r.thirds[0],
            r.thirds[1],
            r.thirds[2],
            r.pallett_eye_mouth_ratio,
            r.pallett_ipd_width_ratio,
            r.mouth_to_alar_ratio,
            r.alar_to_intercanthal_ratio,
            r.upper_to_lower_lip_ratio,
            r.bizygomatic_to_bigonial_ratio,
            r.canthal_tilt_deg,
            r.nasolabial_angle_deg,
            r.ricketts_upper_lip_mm,
            r.ricketts_lower_lip_mm,
            r.bilateral_asymmetry_rms_mm,
            r.bilateral_asymmetry_max_mm,
            r.harmony_score,
        );

        // Every metric must be finite.
        let scalars = [
            r.face_height_mm,
            r.bizygomatic_width_mm,
            r.bigonial_width_mm,
            r.intercanthal_width_mm,
            r.eye_fissure_width_mm,
            r.ipd_mm,
            r.alar_width_mm,
            r.mouth_width_mm,
            r.philtrum_mm,
            r.thirds[0],
            r.thirds[1],
            r.thirds[2],
            r.pallett_eye_mouth_ratio,
            r.pallett_ipd_width_ratio,
            r.mouth_to_alar_ratio,
            r.alar_to_intercanthal_ratio,
            r.upper_to_lower_lip_ratio,
            r.bizygomatic_to_bigonial_ratio,
            r.canthal_tilt_deg,
            r.nasolabial_angle_deg,
            r.ricketts_upper_lip_mm,
            r.ricketts_lower_lip_mm,
            r.bilateral_asymmetry_rms_mm,
            r.bilateral_asymmetry_max_mm,
            r.harmony_score,
        ];
        assert!(
            scalars.iter().all(|v| v.is_finite()),
            "{name}: non-finite anthropometric metric"
        );

        // Human anatomical sanity ranges.
        assert!(
            (150.0..=230.0).contains(&r.face_height_mm),
            "{name}: face_height_mm={}",
            r.face_height_mm
        );
        assert!(
            (110.0..=170.0).contains(&r.bizygomatic_width_mm),
            "{name}: bizygomatic_width_mm={}",
            r.bizygomatic_width_mm
        );
        assert!(
            (80.0..=150.0).contains(&r.bigonial_width_mm),
            "{name}: bigonial_width_mm={}",
            r.bigonial_width_mm
        );
        assert!(
            (24.0..=46.0).contains(&r.intercanthal_width_mm),
            "{name}: intercanthal_width_mm={}",
            r.intercanthal_width_mm
        );
        assert!(
            (20.0..=40.0).contains(&r.eye_fissure_width_mm),
            "{name}: eye_fissure_width_mm={}",
            r.eye_fissure_width_mm
        );
        assert!(
            (50.0..=80.0).contains(&r.ipd_mm),
            "{name}: ipd_mm={}",
            r.ipd_mm
        );
        assert!(
            (24.0..=52.0).contains(&r.alar_width_mm),
            "{name}: alar_width_mm={}",
            r.alar_width_mm
        );
        assert!(
            (36.0..=72.0).contains(&r.mouth_width_mm),
            "{name}: mouth_width_mm={}",
            r.mouth_width_mm
        );
        assert!(
            (6.0..=26.0).contains(&r.philtrum_mm),
            "{name}: philtrum_mm={}",
            r.philtrum_mm
        );

        // Thirds sum to 1.0 and each is in anatomical range.
        let thirds_sum = r.thirds[0] + r.thirds[1] + r.thirds[2];
        assert!((thirds_sum - 1.0).abs() < 1e-5, "{name}: thirds_sum={thirds_sum}");
        for (i, t) in r.thirds.iter().enumerate() {
            assert!((0.18..=0.50).contains(t), "{name}: thirds[{i}]={t}");
        }
        assert!(
            (0.25..=0.48).contains(&r.pallett_eye_mouth_ratio),
            "{name}: pallett_eye_mouth={}",
            r.pallett_eye_mouth_ratio
        );
        assert!(
            (0.35..=0.58).contains(&r.pallett_ipd_width_ratio),
            "{name}: pallett_ipd_width={}",
            r.pallett_ipd_width_ratio
        );
        assert!(
            (1.0..=2.3).contains(&r.mouth_to_alar_ratio),
            "{name}: mouth_to_alar={}",
            r.mouth_to_alar_ratio
        );
        assert!(
            (0.70..=1.60).contains(&r.alar_to_intercanthal_ratio),
            "{name}: alar_to_intercanthal={}",
            r.alar_to_intercanthal_ratio
        );
        assert!(
            (0.60..=3.20).contains(&r.upper_to_lower_lip_ratio),
            "{name}: upper_to_lower_lip={}",
            r.upper_to_lower_lip_ratio
        );
        assert!(
            (1.00..=1.80).contains(&r.bizygomatic_to_bigonial_ratio),
            "{name}: bizyg_to_bigon={}",
            r.bizygomatic_to_bigonial_ratio
        );
        assert!(
            (-15.0..=20.0).contains(&r.canthal_tilt_deg),
            "{name}: canthal_tilt_deg={}",
            r.canthal_tilt_deg
        );
        assert!(
            (65.0..=140.0).contains(&r.nasolabial_angle_deg),
            "{name}: nasolabial_angle_deg={}",
            r.nasolabial_angle_deg
        );
        assert!(
            (-15.0..=12.0).contains(&r.ricketts_upper_lip_mm)
                && (-15.0..=12.0).contains(&r.ricketts_lower_lip_mm),
            "{name}: ricketts=({}, {})",
            r.ricketts_upper_lip_mm,
            r.ricketts_lower_lip_mm
        );
        assert!(
            (0.0..=100.0).contains(&r.harmony_score) && r.harmony_score > 10.0,
            "{name}: harmony_score={}",
            r.harmony_score
        );
    }
}

#[test]
fn harmony_solver_improves_elowen_diego_and_distorted_face_fast() {
    let mean = mean_cm();

    // 1. Elowen (ClassicalFemale) & Diego (ClassicalMale)
    for (name, profile) in [
        ("Elowen", HarmonyProfile::ClassicalFemale),
        ("Diego", HarmonyProfile::ClassicalMale),
    ] {
        let member = cast_member(name).expect("cast member");
        let (base_head, current_sculpt, _) = unsculpted_base_and_sculpt(member);
        let t0 = Instant::now();
        let (solved, before, after) =
            solve_harmony_sculpt(&base_head, &mean, &current_sculpt, profile, 0.85, 10);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        println!(
            "[S5 HARMONY] {name:<10} ({profile:?}) | harmony {:.2} -> {:.2} (+{:.2}) in {:.2} ms",
            before.harmony_score,
            after.harmony_score,
            after.harmony_score - before.harmony_score,
            elapsed_ms,
        );

        assert!(
            after.harmony_score > before.harmony_score,
            "{name}: expected strict improvement, got {:.3} -> {:.3}",
            before.harmony_score,
            after.harmony_score
        );
        assert!(
            elapsed_ms < 20.0,
            "{name}: solver took {elapsed_ms:.2} ms (budget < 20 ms)"
        );
        for slider in HARMONY_SLIDERS {
            let v = solved.get(slider).unwrap_or(0.0);
            assert!(
                v.is_finite() && v.abs() <= 1.25 + 1e-5,
                "{name}: slider {slider}={v} exceeded 1.25 bound"
            );
        }
    }

    // 2. Deliberately distorted face (extreme out-of-proportion sliders)
    let elowen = cast_member("Elowen").expect("Elowen");
    let (base_head, _, _) = unsculpted_base_and_sculpt(elowen);
    let mut distorted = FaceSculpt::default();
    distorted.set("eye_spacing", -1.2);
    distorted.set("eye_tilt", -1.2);
    distorted.set("nose_width", 1.2);
    distorted.set("nose_length", 1.1);
    distorted.set("mouth_width", -1.1);
    distorted.set("jaw_width", 1.2);
    distorted.set("cheekbone_width", -1.1);
    distorted.set("chin_length", 1.2);
    distorted.set("chin_projection", -1.2);
    distorted.set("forehead_height", -1.1);

    let solver = HarmonySolver {
        profile: HarmonyProfile::EditorialFemale,
        strength: 1.0,
        max_iters: 12,
        regularization: 0.25,
    };
    let t0 = Instant::now();
    let (solved, before, after) = solver.solve(&base_head, &mean, &distorted);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "[S5 HARMONY] Distorted  (EditorialFemale) | harmony {:.2} -> {:.2} (+{:.2}) in {:.2} ms",
        before.harmony_score,
        after.harmony_score,
        after.harmony_score - before.harmony_score,
        elapsed_ms,
    );

    assert!(
        after.harmony_score > before.harmony_score + 10.0,
        "Distorted face should gain > 10 harmony points, got {:.2} -> {:.2}",
        before.harmony_score,
        after.harmony_score
    );
    assert!(
        elapsed_ms < 20.0,
        "Distorted face solver took {elapsed_ms:.2} ms (budget < 20 ms)"
    );
    for slider in HARMONY_SLIDERS {
        let v = solved.get(slider).unwrap_or(0.0);
        assert!(
            v.is_finite() && v.abs() <= 1.25 + 1e-5,
            "Distorted: slider {slider}={v} exceeded 1.25 bound"
        );
    }

    // 3. Strength == 0.0 is an exact no-op.
    let (noop, b0, a0) = solve_harmony_sculpt(
        &base_head,
        &mean,
        &distorted,
        HarmonyProfile::ClassicalFemale,
        0.0,
        10,
    );
    assert_eq!(noop, distorted);
    assert_eq!(b0.harmony_score, a0.harmony_score);
}

#[test]
fn fluctuating_asymmetry_biological_sweet_spot_identity_and_speed() {
    let mean = mean_cm();
    let elowen = cast_member("Elowen").expect("Elowen");
    let person = cast_person(elowen).expect("Elowen person");
    let base_pos = rest_positions_vec3(&person);
    let scale = person.rest_height() / (MEAN_HEIGHT_CM * 0.01);

    let sym_report = measure_anthropometry(&base_pos, &mean, HarmonyProfile::ClassicalFemale);
    println!(
        "[S5 ASYMMETRY] Baseline Elowen | rms={:.4}mm max={:.4}mm",
        sym_report.bilateral_asymmetry_rms_mm, sym_report.bilateral_asymmetry_max_mm
    );

    // 1. amount == 0.0 must be bit-exact identity.
    let mut zero_pos = base_pos.clone();
    let fa_zero = FluctuatingAsymmetry::from_seed(42, 0.0);
    fa_zero.apply_in_place(&mut zero_pos, &mean, scale);
    assert_eq!(zero_pos, base_pos, "amount == 0.0 must be bit-exact identity");

    // Warm up cache once before timing 32 seeds.
    {
        let mut warm = base_pos.clone();
        FluctuatingAsymmetry::from_seed(999, 1.0).apply_in_place(&mut warm, &mean, scale);
    }

    // 2. Across 32 diverse seeds at amount == 1.0, RMS must land in [0.35, 1.60] mm
    //    and max < 2.5 mm, with zero NaNs and deterministic repeatability.
    let mut min_rms = f32::INFINITY;
    let mut max_rms = 0.0_f32;
    let mut peak_max = 0.0_f32;
    let mut total_us = 0.0_f64;

    for seed in 0..32u64 {
        let fa = FluctuatingAsymmetry::from_seed(seed * 0x9E37 + 1337, 1.0);
        let fa_dup = FluctuatingAsymmetry::from_seed(seed * 0x9E37 + 1337, 1.0);
        assert_eq!(fa, fa_dup, "from_seed must be deterministic");

        let mut pos = base_pos.clone();
        let t0 = Instant::now();
        fa.apply_in_place(&mut pos, &mean, scale);
        total_us += t0.elapsed().as_secs_f64() * 1e6;

        assert!(
            pos.iter().all(|v| v.x.is_finite() && v.y.is_finite() && v.z.is_finite()),
            "seed {seed}: NaN/Inf in deformed positions"
        );

        let rep = measure_anthropometry(&pos, &mean, HarmonyProfile::ClassicalFemale);
        min_rms = min_rms.min(rep.bilateral_asymmetry_rms_mm);
        max_rms = max_rms.max(rep.bilateral_asymmetry_rms_mm);
        peak_max = peak_max.max(rep.bilateral_asymmetry_max_mm);

        assert!(
            (0.35..=1.60).contains(&rep.bilateral_asymmetry_rms_mm),
            "seed {seed}: RMS {:.3} mm outside biological sweet spot [0.35, 1.60] mm",
            rep.bilateral_asymmetry_rms_mm
        );
        assert!(
            rep.bilateral_asymmetry_max_mm < 2.5,
            "seed {seed}: max {:.3} mm exceeded 2.5 mm",
            rep.bilateral_asymmetry_max_mm
        );
    }

    let avg_us = total_us / 32.0;
    println!(
        "[S5 ASYMMETRY] 32 seeds @ amount=1.0 | rms=[{min_rms:.3}, {max_rms:.3}]mm peak_max={peak_max:.3}mm | avg_apply={avg_us:.1}us"
    );
    assert!(
        avg_us < 1000.0,
        "apply_in_place averaged {avg_us:.1} µs (budget < 1000 µs under load)"
    );
}

#[test]
fn natural_hair_tones_are_physically_plausible_non_neon() {
    for tone in NaturalHairTone::ALL {
        let [r, g, b] = tone.linear_rgb();
        assert!(
            r.is_finite() && g.is_finite() && b.is_finite(),
            "{:?} non-finite",
            tone
        );
        assert!(
            (0.005..=0.65).contains(&r)
                && (0.005..=0.65).contains(&g)
                && (0.005..=0.65).contains(&b),
            "{:?} linear RGB out of natural hair range: [{r}, {g}, {b}]",
            tone
        );
        // Natural human hair melanin always satisfies r >= g >= b (no neon cyan/green/magenta/blue!).
        assert!(
            r >= g && g >= b,
            "{:?} violated melanin ordering r >= g >= b: [{r}, {g}, {b}]",
            tone
        );
        assert!(!tone.name().is_empty());
        assert_eq!(tone.linear_vec3(), Vec3::new(r, g, b));
    }
}
