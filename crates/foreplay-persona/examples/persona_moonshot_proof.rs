// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Wave 3 (`soma-jepa-living-persona-2036`) photorealistic proof renderer on
//! 4 finished `foreplay-persona` people (`Elowen`, `Diego`, `Sky v3`, `Amara v3`):
//!
//! 1. `moonshot_natural_before_after.png`: Cast default (Before) vs Natural
//!    Multi-Melanin Hair + `0.5-1.3 mm` Biological Fluctuating Asymmetry +
//!    Cauchy-Green Tissue Dynamics (After).
//! 2. `moonshot_living_expressions.png`: 4 finished people across 5 states —
//!    Rest, Duchenne Smile (JEPA + WarmExpressive), Talking `m` (bilabial closed),
//!    Talking `f` (labiodental), and Talking `oo` / Strong Expression (with lit mouth).
//! 3. `moonshot_soma_craft_contrast.png`: Identical `FaceContext` driven through
//!    `< 4 KB` `SomaFaceCraft::Deadpan` (top) vs `SomaFaceCraft::WarmExpressive` (bottom).

#![forbid(unsafe_code)]

use std::path::PathBuf;

use foreplay_motion::{FaceContext, FaceInstinct, FaceJepa, SpeechVisemeDriver};
use foreplay_people::{Expression, FaceMuscles};
use foreplay_persona::face_anthropometry::{
    FluctuatingAsymmetry, HarmonyProfile, NaturalHairTone, measure_anthropometry,
};
use foreplay_persona::face_cast::{cast_member, default_cast_member, latest_cast_set};
use foreplay_persona::face_instinct_bridge::{
    LivingPersonaFace, SomaCraftPreset, benchmark_held_out_identities, instinct_to_face_muscles,
};
use foreplay_persona::face_sculpt::MEAN_HEIGHT_CM;
use foreplay_persona::face_studio::{FaceDraft, FaceStudio, Look};
use foreplay_persona::PersonaShapeSpace;
use image::{Rgb, RgbImage};

fn finest_head() -> Option<PersonaShapeSpace> {
    let candidates = [
        std::env::var("FOREPLAY_PERSONA_PSSP").ok(),
        Some("crates/foreplay-persona/data/mhr_lod0.pssp".to_string()),
    ];
    for path in candidates.into_iter().flatten() {
        if let Ok(bytes) = std::fs::read(&path)
            && let Ok(space) = PersonaShapeSpace::from_bytes(&bytes)
        {
            eprintln!("Using finest head PSSP: {path}");
            return Some(space);
        }
    }
    None
}

fn blit(dst: &mut RgbImage, ox: u32, oy: u32, w: usize, h: usize, rgb: &[u8]) {
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            dst.put_pixel(
                ox + x as u32,
                oy + y as u32,
                Rgb([rgb[idx], rgb[idx + 1], rgb[idx + 2]]),
            );
        }
    }
}

fn seed_for(name: &str) -> u64 {
    name.bytes()
        .fold(17u64, |h, b| h.wrapping_mul(31).wrapping_add(u64::from(b)))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_dir = PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "/tmp/genny-v5-proof".to_string()),
    );
    std::fs::create_dir_all(&out_dir)?;

    let (set_name, _) = latest_cast_set();
    eprintln!(
        "Newest face set: `{set_name}` | default: `{}`",
        default_cast_member().name
    );

    let bench = benchmark_held_out_identities();
    eprintln!(
        "Held-out identity benchmark ({} train / {} unseen): linear_rms={:.4} instinct_rms={:.4} jepa_rms={:.4} onset={:.3}s lr_asym={:.4} beats_linear={}",
        bench.train_identities,
        bench.held_out_identities,
        bench.linear_blend_rms,
        bench.instinct_rms,
        bench.jepa_rms,
        bench.felt_smile_onset_s,
        bench.mean_lr_asymmetry,
        bench.beats_linear_blend
    );

    let mut studio = FaceStudio::new(finest_head());
    let instinct = FaceInstinct::train_default_starter();
    let jepa = FaceJepa::train_default_starter();

    // 4 finished people covering LIFELIKE + V3 + diverse skin/sex/hair.
    let cast: [(&str, NaturalHairTone); 4] = [
        ("Elowen", NaturalHairTone::DarkChestnut),
        ("Diego", NaturalHairTone::Espresso),
        ("Sky v3", NaturalHairTone::HoneyBlonde),
        ("Amara v3", NaturalHairTone::SoftBlack),
    ];

    // Extract real timed-phoneme speech frames for m (bilabial), f (labiodental), oo (rounded).
    let speech_mpf = SpeechVisemeDriver::from_text("mama papa fafa", 1.8, 60.0);
    let m_idx = speech_mpf
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.values[44].total_cmp(&b.1.values[44]))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let f_idx = speech_mpf
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.values[38].total_cmp(&b.1.values[38]))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let speech_oo = SpeechVisemeDriver::from_text("ooh whoo", 1.2, 60.0);
    let oo_idx = speech_oo
        .iter()
        .enumerate()
        .max_by(|a, b| {
            let sa = a.1.values[26] + a.1.values[34];
            let sb = b.1.values[26] + b.1.values[34];
            sa.total_cmp(&sb)
        })
        .map(|(i, _)| i)
        .unwrap_or(0);

    let m_muscles = instinct_to_face_muscles(&speech_mpf[m_idx]);
    let f_muscles = instinct_to_face_muscles(&speech_mpf[f_idx]);
    let oo_muscles = instinct_to_face_muscles(&speech_oo[oo_idx]);

    let (tw, th, pad) = (320usize, 380usize, 8usize);

    // -----------------------------------------------------------------------
    // Sheet 1: Before (Cast Default) vs After (Natural Hair + Biological FA + Tissue)
    // -----------------------------------------------------------------------
    let mut before_after = RgbImage::from_pixel(
        (cast.len() * tw + (cast.len() + 1) * pad) as u32,
        (2 * th + 3 * pad) as u32,
        Rgb([26, 28, 34]),
    );
    for (col, &(name, hair_tone)) in cast.iter().enumerate() {
        let who = cast_member(name).expect("cast exists");
        let draft = FaceDraft::of(name).expect("cast exists");
        let (head_m, mean_cm, height_m) = studio.settled_head(&draft)?;
        let profile = if who.man {
            HarmonyProfile::ClassicalMale
        } else {
            HarmonyProfile::ClassicalFemale
        };
        let anthro = measure_anthropometry(head_m, mean_cm, profile);
        let mut head_fa = head_m.to_vec();
        FluctuatingAsymmetry::from_seed(seed_for(name), 1.0)
            .apply_in_place(&mut head_fa, mean_cm, height_m / (MEAN_HEIGHT_CM * 0.01));
        let anthro_fa = measure_anthropometry(&head_fa, mean_cm, profile);
        let gap_m = studio.measure_posed_lip_gap_mm(&draft, &m_muscles)?;
        let gap_f = studio.measure_posed_lip_gap_mm(&draft, &f_muscles)?;
        let gap_oo = studio.measure_posed_lip_gap_mm(&draft, &oo_muscles)?;
        eprintln!(
            "{name:10} | harmony={:5.1} asym={:.2}mm -> FA asym={:.2}mm | lip_gap(m)={:.2}mm lip_gap(f)={:.2}mm lip_gap(oo)={:.2}mm",
            anthro.harmony_score,
            anthro.bilateral_asymmetry_rms_mm,
            anthro_fa.bilateral_asymmetry_rms_mm,
            gap_m,
            gap_f,
            gap_oo
        );

        let before_look = Look {
            width: tw,
            height: th,
            alive: Some(0.0),
            hair: true,
            fine: true,
            ..Look::default()
        };
        let pic_before = studio.draw(&draft, &before_look)?;
        blit(
            &mut before_after,
            (pad + col * (tw + pad)) as u32,
            pad as u32,
            pic_before.width,
            pic_before.height,
            &pic_before.rgb,
        );

        let after_look = Look {
            width: tw,
            height: th,
            alive: Some(0.0),
            hair: true,
            hair_tone: Some(hair_tone),
            fluctuating_asymmetry: Some(FluctuatingAsymmetry::from_seed(seed_for(name), 1.0)),
            tissue_dynamics: true,
            fine: true,
            ..Look::default()
        };
        let pic_after = studio.draw(&draft, &after_look)?;
        blit(
            &mut before_after,
            (pad + col * (tw + pad)) as u32,
            (2 * pad + th) as u32,
            pic_after.width,
            pic_after.height,
            &pic_after.rgb,
        );
    }
    let ba_path = out_dir.join("moonshot_natural_before_after.png");
    before_after.save(&ba_path)?;
    eprintln!("Wrote {}", ba_path.display());

    // -----------------------------------------------------------------------
    // Sheet 2: 4 Finished People x 5 Live States (Rest, Smile, Talk-m, Talk-f, oo/Strong)
    // -----------------------------------------------------------------------
    let cols = 5usize;
    let mut expr_sheet = RgbImage::from_pixel(
        (cols * tw + (cols + 1) * pad) as u32,
        (cast.len() * th + (cast.len() + 1) * pad) as u32,
        Rgb([26, 28, 34]),
    );
    let smile_ctx = FaceContext {
        valence: 0.85,
        arousal: 0.50,
        social_smile: 0.90,
        ..FaceContext::default()
    };

    for (row, &(name, hair_tone)) in cast.iter().enumerate() {
        let who = cast_member(name).expect("cast exists");
        let draft = FaceDraft::of(name).expect("cast exists");
        let fa = FluctuatingAsymmetry::from_seed(seed_for(name), 1.0);

        let mut living = LivingPersonaFace::new(who, instinct.clone(), seed_for(name))
            .with_jepa(jepa.clone());
        living.set_craft(Some(SomaCraftPreset::WarmExpressive.build(name)));
        let mut jepa_smile = FaceMuscles::default();
        for _ in 0..16 {
            jepa_smile = living.step_with_lookahead(&smile_ctx, Some(&smile_ctx), 1.0 / 30.0);
        }
        jepa_smile.blink = [0.0, 0.0];

        let strong_expr = if row % 2 == 0 {
            oo_muscles
        } else {
            Expression::Surprised.muscles()
        };

        let states: [(FaceMuscles, Option<f32>); 5] = [
            (FaceMuscles::default(), Some(0.0)), // Rest
            (jepa_smile, None),                  // JEPA + WarmExpressive Smile (already composited via RestingFace)
            (m_muscles, None),                   // Talking `m` (pure closed bilabial)
            (f_muscles, None),                   // Talking `f` (pure labiodental)
            (strong_expr, Some(0.0)),            // Talking `oo` / Strong Surprise
        ];

        for (col, (muscles, alive)) in states.into_iter().enumerate() {
            let look = Look {
                width: tw,
                height: th,
                muscles,
                alive,
                hair: true,
                hair_tone: Some(hair_tone),
                fluctuating_asymmetry: Some(fa),
                tissue_dynamics: true,
                fine: true,
                ..Look::default()
            };
            let pic = studio.draw(&draft, &look)?;
            blit(
                &mut expr_sheet,
                (pad + col * (tw + pad)) as u32,
                (pad + row * (th + pad)) as u32,
                pic.width,
                pic.height,
                &pic.rgb,
            );
        }
    }
    let expr_path = out_dir.join("moonshot_living_expressions.png");
    expr_sheet.save(&expr_path)?;
    eprintln!("Wrote {}", expr_path.display());

    // -----------------------------------------------------------------------
    // Sheet 3: Soma .craft Contrast (< 4 KB Deadpan vs WarmExpressive on identical input)
    // -----------------------------------------------------------------------
    let mut craft_sheet = RgbImage::from_pixel(
        (cast.len() * tw + (cast.len() + 1) * pad) as u32,
        (2 * th + 3 * pad) as u32,
        Rgb([26, 28, 34]),
    );
    let shared_ctx = FaceContext {
        valence: 0.75,
        arousal: 0.45,
        social_smile: 0.80,
        ..FaceContext::default()
    };
    let deadpan_craft = SomaCraftPreset::Deadpan.build("deadpan");
    let warm_craft = SomaCraftPreset::WarmExpressive.build("warm_expressive");
    eprintln!(
        "Soma .craft binary sizes: deadpan={} bytes | warm_expressive={} bytes (< 4096 B)",
        deadpan_craft.to_bytes().len(),
        warm_craft.to_bytes().len()
    );

    for (col, &(name, hair_tone)) in cast.iter().enumerate() {
        let who = cast_member(name).expect("cast exists");
        let draft = FaceDraft::of(name).expect("cast exists");
        let fa = FluctuatingAsymmetry::from_seed(seed_for(name), 1.0);

        for (row, craft) in [(0usize, &deadpan_craft), (1usize, &warm_craft)] {
            let mut actor = LivingPersonaFace::new(who, instinct.clone(), seed_for(name))
                .with_jepa(jepa.clone());
            actor.set_craft(Some(craft.clone()));
            let mut muscles = FaceMuscles::default();
            for _ in 0..18 {
                muscles = actor.step_with_lookahead(&shared_ctx, Some(&shared_ctx), 1.0 / 30.0);
            }
            muscles.blink = [0.0, 0.0];
            let look = Look {
                width: tw,
                height: th,
                muscles,
                alive: None, // `LivingPersonaFace` already composited `RestingFace`
                hair: true,
                hair_tone: Some(hair_tone),
                fluctuating_asymmetry: Some(fa),
                tissue_dynamics: true,
                fine: true,
                ..Look::default()
            };
            let pic = studio.draw(&draft, &look)?;
            blit(
                &mut craft_sheet,
                (pad + col * (tw + pad)) as u32,
                (pad + row * (th + pad)) as u32,
                pic.width,
                pic.height,
                &pic.rgb,
            );
        }
    }
    let craft_path = out_dir.join("moonshot_soma_craft_contrast.png");
    craft_sheet.save(&craft_path)?;
    eprintln!("Wrote {}", craft_path.display());

    Ok(())
}
