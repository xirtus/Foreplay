// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! End-to-end verification of `foreplay-persona::society_face_bridge` against
//! live `foreplay-eris::society` types, acoustic physics, and `LivingPersonaFace`.

use foreplay_eris::acoustic as eris_acoustic;
use foreplay_eris::society::{
    AcousticBroadcast, AcousticRing, CrowdAcousticProfile, DualCultureField, HostIncident,
    MemeKind, OutletKind, PersonaTraits, SimpleRoadGraph, SocietyState, SupplyLedger,
};
use foreplay_motion::FaceInstinct;
use foreplay_people::FaceMuscles;
use foreplay_persona::crowd_lod::GAIT_BRISK_WALK;
use foreplay_persona::face_cast::default_cast_member;
use foreplay_persona::face_instinct_bridge::LivingPersonaFace;
use foreplay_persona::npc_voice::{Delivery, VisemeSpan, VoiceCue};
use foreplay_persona::society_face_bridge::{
    ALERT_AUDIBILITY_THRESHOLD, CONVERSATION_DB_SPL, DEFAULT_AMBIENT_DB, FULL_AUDIBILITY_SNR_DB,
    MAX_HEARING_RANGE_M, MAX_VISEME_ID, SHOUT_DB_SPL, SUNG_DB_SPL, SocietyAcousticPacket,
    SocietyCrowdProfile, SocietyDualCulture, SocietyPersonaCue, SocietyTraitProfile,
    WALL_OCCLUSION_DB, WHISPER_DB_SPL, acoustic_profile_to_crowd_mood, apply_society_cue_to_face,
    evaluate_society_persona_cue, project_acoustic_packets_to_visemes,
};

fn crowd_profile_from_eris(p: &CrowdAcousticProfile) -> SocietyCrowdProfile {
    SocietyCrowdProfile {
        total_people: p.total_people,
        happy: p.happy,
        angry: p.angry,
        panic: p.panic,
        mourn: p.mourn,
        density: p.density,
        distance_m: p.distance_m,
        ambient_db_spl: p.ambient_db_spl,
    }
}

fn dual_culture_from_eris(d: &DualCultureField) -> SocietyDualCulture {
    SocietyDualCulture {
        channels: d.channels,
    }
}

fn traits_from_eris(t: PersonaTraits) -> SocietyTraitProfile {
    SocietyTraitProfile {
        skepticism: t.skepticism,
        social: t.social,
        status: t.status,
        impulsive: t.impulsive,
        town: t.town,
        salt: t.salt,
    }
}

fn packet_from_eris(b: &AcousticBroadcast) -> SocietyAcousticPacket {
    SocietyAcousticPacket {
        meme_id: b.meme_id,
        town: b.town,
        effort_code: b.effort_code,
        barge_in: b.barge_in,
        range_m: b.range_m,
        headline_bytes: b.headline_bytes,
        headline_len: b.headline_len,
        viseme_hints: b.viseme_hints,
    }
}

fn assert_clean_f32(v: f32, label: &str) {
    assert!(v.is_finite(), "{label} must be finite, got {v}");
    if v == 0.0 {
        assert!(!v.is_sign_negative(), "{label} must not be -0.0");
    }
}

fn facial_tension_score(m: &FaceMuscles) -> f32 {
    0.5 * (m.corrugator[0] + m.corrugator[1])
        + 0.5 * (m.frontalis_inner[0] + m.frontalis_inner[1])
        + 0.5 * (m.levator_palpebrae[0] + m.levator_palpebrae[1])
        + 0.5 * (m.risorius[0] + m.risorius[1])
        + 0.5 * (m.lip_tighten[0] + m.lip_tighten[1])
}

#[test]
fn pod_abi_and_math_parity_with_foreplay_eris() {
    assert_eq!(
        std::mem::size_of::<SocietyCrowdProfile>(),
        std::mem::size_of::<CrowdAcousticProfile>()
    );
    assert_eq!(
        std::mem::size_of::<SocietyDualCulture>(),
        std::mem::size_of::<DualCultureField>()
    );
    assert_eq!(
        std::mem::size_of::<SocietyTraitProfile>(),
        std::mem::size_of::<PersonaTraits>()
    );
    assert_eq!(
        std::mem::size_of::<SocietyAcousticPacket>(),
        std::mem::size_of::<AcousticBroadcast>()
    );

    assert_eq!(WHISPER_DB_SPL, eris_acoustic::WHISPER_DB_SPL);
    assert_eq!(CONVERSATION_DB_SPL, eris_acoustic::CONVERSATION_DB_SPL);
    assert_eq!(SUNG_DB_SPL, eris_acoustic::SUNG_DB_SPL);
    assert_eq!(SHOUT_DB_SPL, eris_acoustic::SHOUT_DB_SPL);
    assert_eq!(DEFAULT_AMBIENT_DB, eris_acoustic::DEFAULT_AMBIENT_DB);
    assert_eq!(WALL_OCCLUSION_DB, eris_acoustic::WALL_OCCLUSION_DB);
    assert_eq!(FULL_AUDIBILITY_SNR_DB, eris_acoustic::FULL_AUDIBILITY_SNR_DB);
    assert_eq!(
        ALERT_AUDIBILITY_THRESHOLD,
        eris_acoustic::ALERT_AUDIBILITY_THRESHOLD
    );
    assert_eq!(MAX_HEARING_RANGE_M, eris_acoustic::MAX_HEARING_RANGE_M);

    let graph = SimpleRoadGraph::ring(8, 2);
    let mut society = SocietyState::new(&graph, SupplyLedger::new(100_000, 50_000, 50_000, 200));
    let _ = society.report_incident(
        &graph,
        HostIncident::Fire {
            edge: 0,
            severity_u8: 220,
        },
        None,
    );
    let _ = society.media.broadcast(
        0,
        MemeKind::Cultural,
        OutletKind::Radio,
        u32::MAX,
        "Lantern parade along the pier",
    );

    let eris_dual = society.town_dual_culture(0);
    let pod_dual = dual_culture_from_eris(&eris_dual);
    for id in 0..64u32 {
        let town = (id % 2) as u16;
        let et = PersonaTraits::from_resident(id, town);
        let pt = SocietyTraitProfile::from_resident(id, town);
        assert_eq!(pt, traits_from_eris(et));
        let ea = eris_dual.eval_traits(et);
        let pa = pod_dual.eval_traits(pt);
        assert!(
            (ea - pa).abs() < 1e-6,
            "affinity mismatch for resident {id}: eris={ea} vs pod={pa}"
        );
    }

    let mut ring = AcousticRing::new();
    let count = society.collect_acoustics(0, &mut ring);
    assert!(count >= 2);
    for eris_pkt in ring.as_slice() {
        let pod_pkt = packet_from_eris(eris_pkt);
        assert_eq!(pod_pkt.headline(), eris_pkt.headline());
        assert_eq!(pod_pkt.db_spl_1m(), eris_pkt.db_spl_1m());
        for (dist, occ, amb) in [(4.0, false, 38.0), (15.0, true, 52.0), (40.0, false, 45.0)] {
            let ea = eris_pkt.audibility_at(dist, occ, amb);
            let pa = pod_pkt.audibility_at(dist, occ, amb);
            assert!((ea - pa).abs() < 1e-6);
            assert_eq!(
                eris_pkt.alerts_listener_at(dist, occ, amb),
                pod_pkt.alerts_listener_at(dist, occ, amb)
            );
            assert!(
                (eris_pkt.effective_range_m(occ, amb) - pod_pkt.effective_range_m(occ, amb)).abs()
                    < 1e-5
            );
        }
    }
}

#[test]
fn acoustic_profile_to_crowd_mood_lossless_and_sanitized() {
    let graph = SimpleRoadGraph::ring(6, 1);
    let mut society = SocietyState::new(&graph, SupplyLedger::new(80_000, 40_000, 40_000, 120));
    let _ = society.media.broadcast(
        0,
        MemeKind::Cultural,
        OutletKind::Radio,
        u32::MAX,
        "Square music festival underway",
    );
    let eris_profile = society.town_acoustic_profile(&graph, 0, 320, 12.0);
    let pod_profile = crowd_profile_from_eris(&eris_profile);
    let mood = acoustic_profile_to_crowd_mood(&pod_profile);

    assert_eq!(mood.total_people, eris_profile.total_people);
    assert_eq!(mood.happy, eris_profile.happy);
    assert_eq!(mood.angry, eris_profile.angry);
    assert_eq!(mood.panic, eris_profile.panic);
    assert_eq!(mood.mourn, eris_profile.mourn);
    assert!(mood.happy > 0.5);

    let dirty = SocietyCrowdProfile {
        total_people: 77,
        happy: f32::NAN,
        angry: f32::INFINITY,
        panic: -0.0,
        mourn: 2.75,
        density: f32::NEG_INFINITY,
        distance_m: f32::NAN,
        ambient_db_spl: f32::NAN,
    };
    let clean = acoustic_profile_to_crowd_mood(&dirty);
    assert_eq!(clean.total_people, 77);
    assert_eq!(clean.happy.to_bits(), 0.0_f32.to_bits());
    assert_eq!(clean.angry.to_bits(), 0.0_f32.to_bits());
    assert_eq!(clean.panic.to_bits(), 0.0_f32.to_bits());
    assert_eq!(clean.mourn, 1.0);
}

#[test]
fn calm_happy_vs_panicked_barge_in_society_cue_and_living_face() {
    let graph = SimpleRoadGraph::ring(8, 2);
    let mut society = SocietyState::new(&graph, SupplyLedger::new(100_000, 50_000, 50_000, 200));

    // Town 0: calm happy cultural square.
    let _ = society.media.broadcast(
        0,
        MemeKind::Cultural,
        OutletKind::Radio,
        u32::MAX,
        "Harbor festival music at the plaza",
    );
    let _ = society.media.broadcast(
        0,
        MemeKind::ProductAd,
        OutletKind::Ad,
        u32::MAX,
        "Fresh warm bread at the market",
    );

    // Town 1: active incidents + shouting barge-in alerts + debunked rumors (anger/backlash).
    let _ = society.report_incident(
        &graph,
        HostIncident::Crash {
            edge: 1,
            driver: 10,
            severity_u8: 250,
        },
        None,
    );
    let _ = society.report_incident(
        &graph,
        HostIncident::Fire {
            edge: 3,
            severity_u8: 255,
        },
        None,
    );
    let _ = society.report_incident(
        &graph,
        HostIncident::RoadBlock {
            edge: 5,
            severity_u8: 240,
        },
        None,
    );
    for (edge, headline) in [(7, "Bridge is totally safe"), (1, "No delays at all")] {
        let id = society
            .media
            .broadcast(1, MemeKind::Rumor, OutletKind::Eristagram, edge, headline)
            .expect("rumor broadcast should fit");
        assert!(society.media.repeat_broadcast(id, 10));
        assert!(society.media.apply_reality_check(id, 1.0));
    }

    let calm_dual = dual_culture_from_eris(&society.town_dual_culture(0));
    let calm_profile =
        crowd_profile_from_eris(&society.town_acoustic_profile(&graph, 0, 200, 15.0));

    let panic_dual = dual_culture_from_eris(&society.town_dual_culture(1));
    let panic_profile =
        crowd_profile_from_eris(&society.town_acoustic_profile(&graph, 1, 800, 6.0));
    let mut panic_ring = AcousticRing::new();
    let aired = society.collect_acoustics(1, &mut panic_ring);
    assert!(aired >= 3);
    assert!(panic_ring.has_barge_in());
    let top_shout = packet_from_eris(&panic_ring.as_slice()[0]);
    assert!(top_shout.barge_in);
    assert_eq!(top_shout.effort_code, 2);

    let traits = SocietyTraitProfile {
        skepticism: 60,
        social: 190,
        status: 150,
        impulsive: 160,
        town: 0,
        salt: 1,
    };
    let calm_cue = evaluate_society_persona_cue(&calm_dual, &calm_profile, traits, None);
    let panic_cue =
        evaluate_society_persona_cue(&panic_dual, &panic_profile, traits, Some(&top_shout));

    assert!(!calm_cue.barge_in_alert);
    assert!(panic_cue.barge_in_alert);
    assert_eq!(calm_cue.viseme_id, 0);
    assert!((1..=MAX_VISEME_ID).contains(&panic_cue.viseme_id));
    assert_eq!(panic_cue.delivery, Delivery::Said);
    assert_eq!(panic_cue.gait_cycle, GAIT_BRISK_WALK);
    assert_ne!(calm_cue.gait_cycle, GAIT_BRISK_WALK);
    assert!(
        panic_cue.gait_urgency > calm_cue.gait_urgency + 0.45,
        "panic urgency ({}) must greatly exceed calm ({})",
        panic_cue.gait_urgency,
        calm_cue.gait_urgency
    );
    assert!(panic_cue.skin.adrenaline > calm_cue.skin.adrenaline + 0.4);
    assert!(panic_cue.skin.exertion_sweat > calm_cue.skin.exertion_sweat + 0.3);
    assert!(panic_cue.skin.blush_intensity > calm_cue.skin.blush_intensity + 0.2);
    assert!(panic_cue.skin.heart_rate_bpm > calm_cue.skin.heart_rate_bpm + 50.0);
    assert!(panic_cue.skin.pupil_dilation > calm_cue.skin.pupil_dilation + 0.2);

    let starter = FaceInstinct::train_default_starter();
    let mut calm_face = LivingPersonaFace::new(default_cast_member(), starter.clone(), 42);
    let mut panic_face = LivingPersonaFace::new(default_cast_member(), starter, 42);

    let mut calm_out = None;
    let mut panic_out = None;
    for _ in 0..30 {
        calm_out = Some(apply_society_cue_to_face(&calm_cue, &mut calm_face, 1.0 / 30.0));
        panic_out = Some(apply_society_cue_to_face(&panic_cue, &mut panic_face, 1.0 / 30.0));
    }
    let calm_out = calm_out.expect("calm tick output");
    let panic_out = panic_out.expect("panic tick output");

    assert!(panic_out.context.fear > calm_out.context.fear + 0.5);
    assert!(panic_out.context.arousal > calm_out.context.arousal + 0.4);
    assert!(panic_out.context.heart_norm > calm_out.context.heart_norm + 0.4);
    assert!(panic_out.context.valence < calm_out.context.valence - 0.3);
    assert!(panic_out.skin.adrenaline > calm_out.skin.adrenaline + 0.5);
    assert!(panic_out.skin.exertion_sweat > calm_out.skin.exertion_sweat + 0.4);
    assert!(panic_out.skin.blush_intensity > calm_out.skin.blush_intensity + 0.2);
    assert!(panic_out.skin.heart_rate_bpm > calm_out.skin.heart_rate_bpm + 50.0);
    assert!(panic_out.skin.pupil_dilation > calm_out.skin.pupil_dilation + 0.2);
    assert!(
        panic_out.spectral_skin.erythema_index > calm_out.spectral_skin.erythema_index + 0.05,
        "flushed panicked skin should show higher erythema: panic={} vs calm={}",
        panic_out.spectral_skin.erythema_index,
        calm_out.spectral_skin.erythema_index
    );
    assert!(
        panic_out.spectral_skin.specular_roughness < calm_out.spectral_skin.specular_roughness - 0.1,
        "sweaty panicked skin should have lower specular roughness: panic={} vs calm={}",
        panic_out.spectral_skin.specular_roughness,
        calm_out.spectral_skin.specular_roughness
    );

    let calm_tension = facial_tension_score(&calm_out.muscles);
    let panic_tension = facial_tension_score(&panic_out.muscles);
    assert!(
        panic_tension > calm_tension + 0.4,
        "panicked barge-in face tension ({panic_tension:.3}) must exceed calm happy face ({calm_tension:.3})"
    );

    // Pure non-angry silent terror produces vasoconstrictive fear pallor (`flush < 0`, `pallor > 0`).
    let terror_profile = SocietyCrowdProfile {
        total_people: 120,
        happy: 0.0,
        angry: 0.0,
        panic: 0.95,
        mourn: 0.0,
        density: 0.5,
        distance_m: 8.0,
        ambient_db_spl: 62.0,
    };
    let terror_cue =
        evaluate_society_persona_cue(&SocietyDualCulture::default(), &terror_profile, traits, None);
    assert!(terror_cue.vitals.flush < -0.2);
    let mut terror_face =
        LivingPersonaFace::new(default_cast_member(), FaceInstinct::neutral("pallor-probe"), 7);
    let terror_out = apply_society_cue_to_face(&terror_cue, &mut terror_face, 1.0 / 30.0);
    assert!(terror_out.pallor > 0.2, "expected fear pallor, got {}", terror_out.pallor);

    // Sung broadcast selects `Delivery::Sung` and `VoiceCue::Sing`.
    let sung_pkt = SocietyAcousticPacket::from_headline(
        99,
        0,
        3,
        false,
        80.0,
        "Sail away over the harbor tide",
    );
    let sung_cue = evaluate_society_persona_cue(&calm_dual, &calm_profile, traits, Some(&sung_pkt));
    assert_eq!(sung_cue.delivery, Delivery::Sung);
    assert_eq!(sung_cue.voice_cue, VoiceCue::Sing);
}

#[test]
fn project_acoustic_packets_to_visemes_audible_shout_vs_occluded_and_masked_whisper() {
    let graph = SimpleRoadGraph::ring(4, 1);
    let mut society = SocietyState::new(&graph, SupplyLedger::new(50_000, 25_000, 25_000, 80));

    let _ = society.report_incident(
        &graph,
        HostIncident::Fire {
            edge: 0,
            severity_u8: 250,
        },
        None,
    );
    let _ = society.media.broadcast(
        0,
        MemeKind::Rumor,
        OutletKind::Eristagram,
        1,
        "Someone saw smoke by the pier",
    );

    let mut ring = AcousticRing::new();
    let n = society.collect_acoustics(0, &mut ring);
    assert_eq!(n, 2);
    let packets: Vec<SocietyAcousticPacket> = ring.as_slice().iter().map(packet_from_eris).collect();
    let shout_only = [packets[0]];
    let whisper_only = [packets[1]];
    assert_eq!(shout_only[0].effort_code, 2);
    assert_eq!(whisper_only[0].effort_code, 0);

    let mut spans: Vec<VisemeSpan> = Vec::new();

    // Audible shout at 10 m against 42 dB ambient emits valid monotonic 0..=14 viseme spans.
    let shout_count = project_acoustic_packets_to_visemes(&shout_only, 10.0, false, 42.0, &mut spans);
    assert!(shout_count > 0);
    assert_eq!(shout_count, spans.len());
    let mut prev_end = 0.0_f32;
    let mut saw_non_silent = false;
    for span in &spans {
        assert!(span.phoneme_id <= MAX_VISEME_ID);
        assert_clean_f32(span.start_s, "span.start_s");
        assert_clean_f32(span.end_s, "span.end_s");
        assert!(span.start_s >= prev_end - 1e-6);
        assert!(span.end_s > span.start_s);
        if span.phoneme_id > 0 {
            saw_non_silent = true;
        }
        prev_end = span.end_s;
    }
    assert!(saw_non_silent, "audible shout must emit non-silent speech visemes");

    // Occluded whisper is attenuated below threshold and clears `spans` to 0.
    let occ_count = project_acoustic_packets_to_visemes(&whisper_only, 6.0, true, 38.0, &mut spans);
    assert_eq!(occ_count, 0);
    assert!(spans.is_empty());

    // Unoccluded whisper masked by loud crowd ambient (65 dB) also produces 0 spans.
    let masked_count =
        project_acoustic_packets_to_visemes(&whisper_only, 2.0, false, 65.0, &mut spans);
    assert_eq!(masked_count, 0);
    assert!(spans.is_empty());
}

#[test]
fn determinism_and_degenerate_input_safety() {
    let dual = SocietyDualCulture {
        channels: [0.4, 0.2, 0.1, 0.15, -0.25, 0.5, 0.9, 0.3],
    };
    let profile = SocietyCrowdProfile {
        total_people: 250,
        happy: 0.3,
        angry: 0.4,
        panic: 0.5,
        mourn: 0.1,
        density: 0.6,
        distance_m: 12.0,
        ambient_db_spl: 64.0,
    };
    let traits = SocietyTraitProfile::from_resident(1337, 2);
    let pkt = SocietyAcousticPacket::from_headline(7, 2, 2, true, 90.0, "Detour ahead!");

    let cue_a: SocietyPersonaCue = evaluate_society_persona_cue(&dual, &profile, traits, Some(&pkt));
    let cue_b: SocietyPersonaCue = evaluate_society_persona_cue(&dual, &profile, traits, Some(&pkt));
    assert_eq!(cue_a, cue_b);

    let mut spans_a = Vec::new();
    let mut spans_b = Vec::new();
    let na = project_acoustic_packets_to_visemes(&[pkt], 8.0, false, 45.0, &mut spans_a);
    let nb = project_acoustic_packets_to_visemes(&[pkt], 8.0, false, 45.0, &mut spans_b);
    assert_eq!(na, nb);
    assert_eq!(spans_a, spans_b);

    let mut face_a =
        LivingPersonaFace::new(default_cast_member(), FaceInstinct::neutral("det-a"), 99);
    let mut face_b =
        LivingPersonaFace::new(default_cast_member(), FaceInstinct::neutral("det-a"), 99);
    let out_a = apply_society_cue_to_face(&cue_a, &mut face_a, 1.0 / 60.0);
    let out_b = apply_society_cue_to_face(&cue_b, &mut face_b, 1.0 / 60.0);
    assert_eq!(out_a, out_b);

    // Empty live `AcousticRing::new()` produces 0 spans.
    let empty_ring = AcousticRing::new();
    let empty_packets: Vec<SocietyAcousticPacket> =
        empty_ring.as_slice().iter().map(packet_from_eris).collect();
    assert_eq!(
        project_acoustic_packets_to_visemes(&empty_packets, 5.0, false, 38.0, &mut spans_a),
        0
    );
    assert!(spans_a.is_empty());

    // Degenerate NaN/Inf/-0.0/invalid-UTF-8/u8::MAX inputs stay finite, bounded, and panic-free.
    let bad_dual = SocietyDualCulture {
        channels: [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            f32::NAN,
            f32::INFINITY,
            -5.0,
            f32::NAN,
        ],
    };
    let bad_profile = SocietyCrowdProfile {
        total_people: u32::MAX,
        happy: -0.0,
        angry: f32::NAN,
        panic: f32::INFINITY,
        mourn: f32::NEG_INFINITY,
        density: f32::NAN,
        distance_m: f32::NEG_INFINITY,
        ambient_db_spl: f32::NAN,
    };
    let bad_pkt = SocietyAcousticPacket {
        meme_id: u32::MAX,
        town: u16::MAX,
        effort_code: u8::MAX,
        barge_in: true,
        range_m: f32::NAN,
        headline_bytes: [0xFF; 96],
        headline_len: u8::MAX,
        viseme_hints: [u8::MAX, 200, 15, 0, 10, 0, 0, 0],
    };

    let bad_cue =
        evaluate_society_persona_cue(&bad_dual, &bad_profile, traits, Some(&bad_pkt));
    assert_clean_f32(bad_cue.culture_affinity, "culture_affinity");
    assert_clean_f32(bad_cue.gait_urgency, "gait_urgency");
    assert_clean_f32(bad_cue.vitals.heart_bpm, "vitals.heart_bpm");
    assert_clean_f32(bad_cue.vitals.breath_depth, "vitals.breath_depth");
    assert_clean_f32(bad_cue.vitals.breath_rate, "vitals.breath_rate");
    assert_clean_f32(bad_cue.vitals.fatigue_mean, "vitals.fatigue_mean");
    assert_clean_f32(bad_cue.vitals.fear, "vitals.fear");
    assert_clean_f32(bad_cue.vitals.arousal, "vitals.arousal");
    assert_clean_f32(bad_cue.vitals.core_temp_c, "vitals.core_temp_c");
    assert_clean_f32(bad_cue.vitals.flush, "vitals.flush");
    assert_clean_f32(bad_cue.vitals.sweat, "vitals.sweat");
    assert_clean_f32(bad_cue.vitals.sp_o2, "vitals.sp_o2");
    assert_clean_f32(bad_cue.skin.heart_rate_bpm, "skin.heart_rate_bpm");
    assert_clean_f32(bad_cue.skin.adrenaline, "skin.adrenaline");
    assert_clean_f32(bad_cue.skin.exertion_sweat, "skin.exertion_sweat");
    assert_clean_f32(bad_cue.skin.blush_intensity, "skin.blush_intensity");
    assert_clean_f32(bad_cue.skin.oral_jaw_open, "skin.oral_jaw_open");
    assert_clean_f32(bad_cue.skin.pupil_dilation, "skin.pupil_dilation");
    assert_eq!(bad_cue.viseme_id, MAX_VISEME_ID);

    // Non-finite listener distance or ambient dB yields 0 spans cleanly.
    assert_eq!(
        project_acoustic_packets_to_visemes(&[bad_pkt], f32::NAN, false, 38.0, &mut spans_a),
        0
    );
    assert_eq!(
        project_acoustic_packets_to_visemes(&[bad_pkt], 2.0, false, f32::INFINITY, &mut spans_a),
        0
    );

    // Audible invalid-UTF-8 packet falls back cleanly to clamped `viseme_hints <= 14`.
    let fallback_count =
        project_acoustic_packets_to_visemes(&[bad_pkt], 2.0, false, 38.0, &mut spans_a);
    assert_eq!(fallback_count, 4);
    assert!(spans_a.iter().all(|s| s.phoneme_id <= MAX_VISEME_ID));
    assert_eq!(spans_a[0].phoneme_id, MAX_VISEME_ID);
    assert_eq!(spans_a[3].phoneme_id, 10);

    // Applying degenerate cue with NaN `dt_s` never panics or emits non-finite outputs.
    let mut bad_face =
        LivingPersonaFace::new(default_cast_member(), FaceInstinct::neutral("bad-probe"), 1);
    let bad_out = apply_society_cue_to_face(&bad_cue, &mut bad_face, f32::NAN);
    assert!(bad_out.skin.heart_rate_bpm.is_finite());
    assert!(bad_out.skin.adrenaline.is_finite());
    assert!(bad_out.skin.exertion_sweat.is_finite());
    assert!(bad_out.skin.blush_intensity.is_finite());
    assert!(bad_out.skin.pupil_dilation.is_finite());
    assert!(bad_out.dermal_flush.is_finite());
    assert!(bad_out.dermal_sweat.is_finite());
    assert!(bad_out.pallor.is_finite());
    assert!(bad_out.cyanosis.is_finite());
    assert!(bad_out.context.to_array().iter().all(|v| v.is_finite()));
    assert!(bad_out.spectral_skin.albedo_rgb.iter().all(|v| v.is_finite()));
}
