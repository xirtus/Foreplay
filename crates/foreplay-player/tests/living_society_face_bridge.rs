// SPDX-License-Identifier: MPL-2.0

use foreplay_eris::acoustic::DEFAULT_AMBIENT_DB;
use foreplay_eris::society::{
    AcousticRing, HostIncident, MemeKind, OutletKind, PersonaTraits, SimpleRoadGraph, SocietyState,
    SupplyLedger,
};
use foreplay_motion::FaceInstinct;
use foreplay_persona::crowd_lod::GAIT_BRISK_WALK;
use foreplay_persona::face_cast::default_cast_member;
use foreplay_persona::npc_voice::Delivery;
use foreplay_persona::society_face_bridge::{
    MAX_VISEME_ID, SocietyAcousticPacket, SocietyCrowdProfile, SocietyDualCulture,
    SocietyTraitProfile,
};
use foreplay_persona::{LivingFaceTickOutput, LivingPersonaFace};
use foreplay_player::living_runtime::{
    LivingPlayerActor, society_acoustic_packet_from_eris, society_crowd_profile_from_eris,
    society_dual_culture_from_eris, society_trait_profile_from_eris,
    step_living_face_from_eris_society, step_living_face_from_society,
};

fn assert_clean_zero_f32(v: f32, label: &str) {
    assert!(v.is_finite(), "{label} must be finite, got {v}");
    if v == 0.0 {
        assert!(!v.is_sign_negative(), "{label} must not be -0.0");
    }
}

fn facial_tension(out: &LivingFaceTickOutput) -> f32 {
    let m = &out.muscles;
    0.5 * (m.corrugator[0] + m.corrugator[1])
        + 0.5 * (m.frontalis_inner[0] + m.frontalis_inner[1])
        + 0.5 * (m.levator_palpebrae[0] + m.levator_palpebrae[1])
        + 0.5 * (m.risorius[0] + m.risorius[1])
        + 0.5 * (m.lip_tighten[0] + m.lip_tighten[1])
}

#[test]
fn calm_vs_barge_in_alert_modulates_viseme_facs_gait_and_skin_flush() {
    let graph = SimpleRoadGraph::ring(8, 2);
    let mut society = SocietyState::new(&graph, SupplyLedger::new(100_000, 50_000, 50_000, 200));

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

    let calm_dual = society.town_dual_culture(0);
    let calm_profile = society.town_acoustic_profile(&graph, 0, 200, 15.0);
    let alert_dual = society.town_dual_culture(1);
    let alert_profile = society.town_acoustic_profile(&graph, 1, 800, 6.0);

    let mut ring = AcousticRing::new();
    assert!(society.collect_acoustics(1, &mut ring) >= 3);
    assert!(ring.has_barge_in());
    let shout = ring.as_slice()[0];
    assert!(shout.barge_in);
    assert_eq!(shout.effort_code, 2);

    let traits = PersonaTraits {
        skepticism: 60,
        social: 190,
        status: 150,
        impulsive: 160,
        town: 0,
        salt: 1,
    };

    // Pod-conversion helpers preserve exact field values bit-for-bit.
    assert_eq!(society_dual_culture_from_eris(&calm_dual).channels, calm_dual.channels);
    assert_eq!(
        society_crowd_profile_from_eris(&calm_profile).ambient_db_spl,
        calm_profile.ambient_db_spl
    );
    assert_eq!(society_trait_profile_from_eris(traits).impulsive, traits.impulsive);
    assert_eq!(society_acoustic_packet_from_eris(&shout).headline(), shout.headline());

    let starter = FaceInstinct::train_default_starter();
    let mut calm_face = LivingPersonaFace::new(default_cast_member(), starter.clone(), 42);
    let mut alert_face = LivingPersonaFace::new(default_cast_member(), starter, 42);

    let mut calm_receipt = None;
    let mut alert_receipt = None;
    for _ in 0..24 {
        calm_receipt = Some(step_living_face_from_eris_society(
            &calm_dual,
            &calm_profile,
            traits,
            None,
            &mut calm_face,
            1.0 / 30.0,
        ));
        alert_receipt = Some(step_living_face_from_eris_society(
            &alert_dual,
            &alert_profile,
            traits,
            Some(&shout),
            &mut alert_face,
            1.0 / 30.0,
        ));
    }
    let calm = calm_receipt.expect("calm receipt");
    let alert = alert_receipt.expect("alert receipt");

    assert!(!calm.cue.barge_in_alert);
    assert!(alert.cue.barge_in_alert);
    assert_eq!(calm.cue.viseme_id, 0);
    assert!((1..=MAX_VISEME_ID).contains(&alert.cue.viseme_id));
    assert_eq!(alert.cue.delivery, Delivery::Said);
    assert_eq!(alert.cue.gait_cycle, GAIT_BRISK_WALK);
    assert_ne!(calm.cue.gait_cycle, GAIT_BRISK_WALK);
    assert!(alert.cue.gait_urgency > calm.cue.gait_urgency + 0.45);
    assert!(alert.cue.skin.blush_intensity > calm.cue.skin.blush_intensity + 0.2);
    assert!(alert.cue.skin.adrenaline > calm.cue.skin.adrenaline + 0.4);
    assert!(alert.cue.skin.exertion_sweat > calm.cue.skin.exertion_sweat + 0.3);
    assert!(alert.cue.skin.heart_rate_bpm > calm.cue.skin.heart_rate_bpm + 50.0);

    assert!(alert.face_output.context.fear > calm.face_output.context.fear + 0.5);
    assert!(alert.face_output.context.arousal > calm.face_output.context.arousal + 0.4);
    assert!(alert.face_output.skin.blush_intensity > calm.face_output.skin.blush_intensity + 0.2);
    assert!(
        alert.face_output.spectral_skin.erythema_index
            > calm.face_output.spectral_skin.erythema_index + 0.05
    );
    assert!(
        alert.face_output.spectral_skin.specular_roughness
            < calm.face_output.spectral_skin.specular_roughness - 0.1
    );
    assert!(facial_tension(&alert.face_output) > facial_tension(&calm.face_output) + 0.4);

    // LivingPlayerActor wrapper forwards cleanly without panicking.
    let mut actor = LivingPlayerActor::default();
    let actor_receipt = actor.step_face_from_eris_society(
        &alert_dual,
        &alert_profile,
        traits,
        Some(&shout),
        1.0 / 30.0,
    );
    assert!(actor_receipt.cue.barge_in_alert);
    assert_eq!(actor_receipt.cue.gait_cycle, GAIT_BRISK_WALK);
    assert!((1..=MAX_VISEME_ID).contains(&actor_receipt.cue.viseme_id));
    assert!(actor_receipt.face_output.skin.blush_intensity > 0.0);
}

#[test]
fn degenerate_nan_inf_and_neg_zero_inputs_stay_finite() {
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
    let traits = SocietyTraitProfile::from_resident(1337, 2);
    let mut face = LivingPersonaFace::new(
        default_cast_member(),
        FaceInstinct::neutral("society-degenerate-probe"),
        1,
    );

    for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, -1.0] {
        let receipt = step_living_face_from_society(
            &bad_dual,
            &bad_profile,
            traits,
            Some(&bad_pkt),
            &mut face,
            bad_dt,
        );
        assert_clean_zero_f32(receipt.cue.culture_affinity, "culture_affinity");
        assert_clean_zero_f32(receipt.cue.gait_urgency, "gait_urgency");
        assert_clean_zero_f32(receipt.cue.vitals.heart_bpm, "vitals.heart_bpm");
        assert_clean_zero_f32(receipt.cue.vitals.flush, "vitals.flush");
        assert_clean_zero_f32(receipt.cue.vitals.sweat, "vitals.sweat");
        assert_clean_zero_f32(receipt.cue.skin.heart_rate_bpm, "skin.heart_rate_bpm");
        assert_clean_zero_f32(receipt.cue.skin.adrenaline, "skin.adrenaline");
        assert_clean_zero_f32(receipt.cue.skin.exertion_sweat, "skin.exertion_sweat");
        assert_clean_zero_f32(receipt.cue.skin.blush_intensity, "skin.blush_intensity");
        assert_eq!(receipt.cue.viseme_id, MAX_VISEME_ID);

        assert!(receipt.face_output.dermal_flush.is_finite());
        assert!(receipt.face_output.dermal_sweat.is_finite());
        assert!(receipt.face_output.dermal_veins.is_finite());
        assert!(receipt.face_output.pallor.is_finite());
        assert!(receipt.face_output.cyanosis.is_finite());
        assert!(receipt.face_output.muscles.jaw_open.is_finite());
        assert!(receipt.face_output.context.to_array().iter().all(|v| v.is_finite()));
        assert!(
            receipt
                .face_output
                .spectral_skin
                .albedo_rgb
                .iter()
                .all(|v| v.is_finite())
        );
    }

    // Pure non-finite ambient stays sanitized cleanly.
    let quiet_profile = SocietyCrowdProfile {
        total_people: 0,
        happy: -0.0,
        angry: -0.0,
        panic: -0.0,
        mourn: -0.0,
        density: -0.0,
        distance_m: f32::NAN,
        ambient_db_spl: f32::NEG_INFINITY,
    };
    let clean = quiet_profile.sanitized();
    assert_eq!(clean.ambient_db_spl, DEFAULT_AMBIENT_DB);
    assert_clean_zero_f32(clean.happy, "clean.happy");
    assert_clean_zero_f32(clean.panic, "clean.panic");
}
