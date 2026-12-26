// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::collections::BTreeSet;
use std::time::Instant;

use bevy_math::Vec3;
use foreplay_motion::eris_link::{
    ErisSpeechPacket, PreparedUtterance, StageFrame, TurnStage, VisemeId, sound_to_viseme,
};
use foreplay_motion::face_instinct::{FACE_MUSCLE_CHANNELS, is_bipolar_channel};
use foreplay_motion::speech::{Phone, Talk};

const FPS: f32 = 30.0;
const DT: f32 = 1.0 / FPS;

fn assert_stage_finite(sf: &StageFrame, label: &str) {
    assert!(sf.waits.looks.is_finite(), "{label}: waits.looks non-finite");
    assert!(sf.stance.hands.iter().all(|h| h.is_finite()), "{label}: hands non-finite");
    assert!(sf.stance.folds.is_finite(), "{label}: folds non-finite");
    assert!(sf.stance.shift.is_finite(), "{label}: shift non-finite");
    assert!(sf.stance.nod.is_finite(), "{label}: nod non-finite");
    assert!(sf.bearing.pace.is_finite(), "{label}: bearing.pace non-finite");
    assert!(sf.bearing.swing.is_finite(), "{label}: bearing.swing non-finite");
    assert!(sf.bearing.slump.is_finite(), "{label}: bearing.slump non-finite");
    assert!(sf.bearing.elbow.is_finite(), "{label}: bearing.elbow non-finite");
    assert!(sf.jaw_open.is_finite() && (0.0..=1.0).contains(&sf.jaw_open), "{label}: jaw_open");
    assert!(sf.look_weight.is_finite() && (0.0..=1.0).contains(&sf.look_weight), "{label}: look_weight");
}

fn assert_utterance_finite(utt: &PreparedUtterance, label: &str) {
    assert!(!utt.frames.is_empty(), "{label}: empty frames");
    for (i, felt) in utt.frames.iter().enumerate() {
        for k in 0..FACE_MUSCLE_CHANNELS {
            let v = felt.face.values[k];
            assert!(v.is_finite(), "{label}: frame {i} ch {k} non-finite");
            let range = if is_bipolar_channel(k) { -1.0..=1.0 } else { 0.0..=1.0 };
            assert!(range.contains(&v), "{label}: frame {i} ch {k} out of range: {v}");
        }
        assert!(felt.head.iter().all(|h| h.is_finite()), "{label}: frame {i} head non-finite");
    }
    for (i, key) in utt.visemes.iter().enumerate() {
        assert!(key.time_s.is_finite() && key.time_s >= 0.0, "{label}: viseme {i} time_s");
        assert!(key.viseme <= 14, "{label}: viseme {i} id out of 0..=14: {}", key.viseme);
        assert!(key.weight.is_finite() && (0.0..=1.0).contains(&key.weight), "{label}: viseme {i} weight");
    }
}

#[test]
fn thirty_second_street_conversation_finite_expressive_and_timed() {
    // Warm up Talk::builtin() once before measuring steady-state preparation latency.
    let _ = Talk::builtin();

    let turns: [(bool, ErisSpeechPacket); 6] = [
        // 1. Price complaint (speaker A, angry + disgusted)
        (
            true,
            ErisSpeechPacket {
                text: "Fourteen silvers for stale bread? The miller lost his mind after the bridge closed.".into(),
                speaker_seed: 101,
                feels: [0.0, 0.0, 0.75, 0.0, 0.35, 0.0, 0.0],
                pace: 1.05,
                pitch: 0.96,
                slurry: 0.0,
                breath: 0.15,
                volume: 1.15,
                duration_s: 5.0,
            },
        ),
        // 2. Rumor gossip (speaker B, surprised, hushed)
        (
            false,
            ErisSpeechPacket {
                text: "Keep your voice down. Word is the captain sold three carts of grain past midnight.".into(),
                speaker_seed: 202,
                feels: [0.0, 0.0, 0.0, 0.25, 0.0, 0.7, 0.0],
                pace: 0.98,
                pitch: 1.04,
                slurry: 0.0,
                breath: 0.25,
                volume: 0.6,
                duration_s: 5.0,
            },
        ),
        // 3. Drunk meme quote (speaker A, happy + slurred)
        (
            true,
            ErisSpeechPacket {
                text: "Ha! If the barrel leans north, follow the foam till the tavern remembers your name!".into(),
                speaker_seed: 101,
                feels: [0.85, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0],
                pace: 0.85,
                pitch: 1.08,
                slurry: 0.8,
                breath: 0.2,
                volume: 1.25,
                duration_s: 5.0,
            },
        ),
        // 4. Dry reply (speaker B, disgusted + mildly angry)
        (
            false,
            ErisSpeechPacket {
                text: "You are swaying on flat cobbles, friend. Nobody buys prophecy from a soaking coat.".into(),
                speaker_seed: 202,
                feels: [0.0, 0.0, 0.35, 0.0, 0.6, 0.0, 0.0],
                pace: 1.0,
                pitch: 0.94,
                slurry: 0.0,
                breath: 0.05,
                volume: 0.95,
                duration_s: 5.0,
            },
        ),
        // 5. Apology (speaker A, sad + breathless)
        (
            true,
            ErisSpeechPacket {
                text: "Alright, alright, I am sorry I snapped. It has been a miserable week for both of us.".into(),
                speaker_seed: 101,
                feels: [0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0],
                pace: 0.9,
                pitch: 0.92,
                slurry: 0.25,
                breath: 0.4,
                volume: 0.8,
                duration_s: 5.0,
            },
        ),
        // 6. Reconciliation (speaker B, happy)
        (
            false,
            ErisSpeechPacket {
                text: "Forget it. Come up the slope and I will split a warm loaf before the rain hits.".into(),
                speaker_seed: 202,
                feels: [0.65, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                pace: 1.02,
                pitch: 1.02,
                slurry: 0.0,
                breath: 0.1,
                volume: 1.0,
                duration_s: 5.0,
            },
        ),
    ];

    // Measure warm preparation latency across the 6 real 5-second utterances.
    let rounds = 10_usize;
    let start_prep = Instant::now();
    let mut prepared: Vec<(bool, PreparedUtterance)> = Vec::with_capacity(turns.len());
    for r in 0..rounds {
        for (is_a, pkt) in &turns {
            let utt = PreparedUtterance::prepare(pkt, FPS);
            if r + 1 == rounds {
                prepared.push((*is_a, utt));
            }
        }
    }
    let total_prep_ms = start_prep.elapsed().as_secs_f64() * 1000.0;
    let avg_prep_ms = total_prep_ms / (rounds * turns.len()) as f64;
    println!(
        "eris_link prepare latency (warm, {rounds}x{} = {} utterances @ {FPS} fps): {avg_prep_ms:.3} ms/utterance ({total_prep_ms:.2} ms total)",
        turns.len(),
        rounds * turns.len()
    );

    let eye_a = Vec3::new(0.0, 1.62, 0.0);
    let eye_b = Vec3::new(0.8, 1.70, 1.2); // slightly uphill on town slope
    let mut stage_a = TurnStage::new(11);
    let mut stage_b = TurnStage::new(29);

    let mut distinct_visemes = BTreeSet::new();
    let mut a_talks_frames = 0_usize;
    let mut b_talks_frames = 0_usize;
    let mut a_meets_listening = 0_usize;
    let mut b_meets_listening = 0_usize;
    let mut a_listen_frames = 0_usize;
    let mut b_listen_frames = 0_usize;
    let mut eye_motion_delta_sum = 0.0_f32;
    let mut listener_nod_peak = 0.0_f32;
    let mut total_frames = 0_usize;

    for (turn_idx, ((is_a_speaker, utt), (_, pkt))) in prepared.iter().zip(&turns).enumerate() {
        assert_utterance_finite(utt, &format!("turn {turn_idx}"));
        for key in &utt.visemes {
            distinct_visemes.insert(key.viseme);
        }

        let frames_in_turn = (utt.duration_s * FPS).round() as usize;
        assert_eq!(frames_in_turn, 150);

        if *is_a_speaker {
            stage_a.set_utterance(Some(utt.clone()));
            stage_b.set_utterance(None);
        } else {
            stage_a.set_utterance(None);
            stage_b.set_utterance(Some(utt.clone()));
        }

        let mut prev_eye = [0.0_f32; 2];
        let mut active_jaw_peak = 0.0_f32;
        for f in 0..frames_in_turn {
            let feels_a = if *is_a_speaker { pkt.feels } else { [0.2, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0] };
            let feels_b = if *is_a_speaker { [0.0, 0.1, 0.0, 0.0, 0.0, 0.25, 0.0] } else { pkt.feels };
            let sa = stage_a.step(DT, *is_a_speaker, eye_b, feels_a);
            let sb = stage_b.step(DT, !*is_a_speaker, eye_a, feels_b);

            assert_stage_finite(&sa, "stage_a");
            assert_stage_finite(&sb, "stage_b");
            assert_eq!(sa.waits.talks, *is_a_speaker);
            assert_eq!(sb.waits.talks, !*is_a_speaker);
            assert_ne!(sa.waits.talks, sb.waits.talks);

            if *is_a_speaker {
                a_talks_frames += 1;
                b_listen_frames += 1;
                b_meets_listening += usize::from(sb.stance.meets);
                listener_nod_peak = listener_nod_peak.max(sb.stance.nod);
                assert_eq!(sb.jaw_open, 0.0);
                active_jaw_peak = active_jaw_peak.max(sa.jaw_open);
            } else {
                b_talks_frames += 1;
                a_listen_frames += 1;
                a_meets_listening += usize::from(sa.stance.meets);
                listener_nod_peak = listener_nod_peak.max(sa.stance.nod);
                assert_eq!(sa.jaw_open, 0.0);
                active_jaw_peak = active_jaw_peak.max(sb.jaw_open);
            }

            let cur_idx = if *is_a_speaker { sa.face_frame_idx } else { sb.face_frame_idx };
            let eye = [utt.frames[cur_idx].face.values[52], utt.frames[cur_idx].face.values[54]];
            if f > 0 {
                eye_motion_delta_sum += (eye[0] - prev_eye[0]).abs() + (eye[1] - prev_eye[1]).abs();
            }
            prev_eye = eye;
            total_frames += 1;
        }
        assert!(active_jaw_peak > 0.15, "turn {turn_idx} speaker jaw stayed closed: {active_jaw_peak}");
    }

    assert_eq!(total_frames, 900, "expected full 30s at 30 fps");
    assert_eq!(a_talks_frames, 450);
    assert_eq!(b_talks_frames, 450);
    assert_eq!(a_listen_frames, 450);
    assert_eq!(b_listen_frames, 450);
    assert!(distinct_visemes.len() >= 10, "expected >= 10 distinct visemes, got {distinct_visemes:?}");
    assert!(distinct_visemes.iter().all(|&id| id <= 14));
    assert!(eye_motion_delta_sum > 0.5, "expected performer eye motion across turns, got {eye_motion_delta_sum}");
    assert!(a_meets_listening > 0 && b_meets_listening > 0, "listeners should meet eyes via Lounge");

    println!(
        "30s conversation OK: frames={total_frames}, visemes={}/15 ({distinct_visemes:?}), eye_delta={eye_motion_delta_sum:.3}, listener_gaze=({}/{}, {}/{}), nod_peak={listener_nod_peak:.3}",
        distinct_visemes.len(),
        a_meets_listening,
        a_listen_frames,
        b_meets_listening,
        b_listen_frames
    );
}

#[test]
fn slurry_visibly_alters_jaw_and_lips_safely() {
    let text = "Pam, buy me a big pump before the barrel tips over!";
    let clean = PreparedUtterance::prepare(
        &ErisSpeechPacket {
            text: text.into(),
            speaker_seed: 42,
            feels: [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            pace: 1.0,
            pitch: 1.0,
            slurry: 0.0,
            breath: 0.0,
            volume: 1.0,
            duration_s: 3.2,
        },
        FPS,
    );
    let slurred = PreparedUtterance::prepare(
        &ErisSpeechPacket {
            text: text.into(),
            speaker_seed: 42,
            feels: [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            pace: 1.0,
            pitch: 1.0,
            slurry: 0.8,
            breath: 0.0,
            volume: 1.0,
            duration_s: 3.2,
        },
        FPS,
    );

    assert_utterance_finite(&clean, "clean");
    assert_utterance_finite(&slurred, "slurred");
    assert_eq!(clean.frames.len(), slurred.frames.len());

    let mut jaw_diff = 0.0_f32;
    let mut lip_close_diff = 0.0_f32;
    let mut clean_vel = 0.0_f32;
    let mut slurred_vel = 0.0_f32;
    let mut clean_bilabial_peak = 0.0_f32;
    let mut slurred_bilabial_peak = 0.0_f32;

    for i in 0..clean.frames.len() {
        let a = &clean.frames[i].face.values;
        let b = &slurred.frames[i].face.values;
        jaw_diff += (a[57] - b[57]).abs();
        lip_close_diff += (a[44] - b[44]).abs();
        clean_bilabial_peak = clean_bilabial_peak.max(a[44]);
        slurred_bilabial_peak = slurred_bilabial_peak.max(b[44]);
        if i > 0 {
            let ap = &clean.frames[i - 1].face.values;
            let bp = &slurred.frames[i - 1].face.values;
            clean_vel += (a[57] - ap[57]).abs() + (a[44] - ap[44]).abs();
            slurred_vel += (b[57] - bp[57]).abs() + (b[44] - bp[44]).abs();
        }
    }

    assert!(jaw_diff > 1.0, "slurry should alter jaw dynamics: {jaw_diff}");
    assert!(lip_close_diff > 5.0, "slurry should soften lip closure dynamics: {lip_close_diff}");
    assert!(
        slurred_bilabial_peak < clean_bilabial_peak,
        "slurry should soften peak bilabial closure: {slurred_bilabial_peak} vs {clean_bilabial_peak}"
    );
    assert!(
        slurred_vel < clean_vel * 0.75,
        "slurry should smooth rapid jaw/lip velocity: {slurred_vel} vs {clean_vel}"
    );

    // Viseme consonant weights also reflect articulation slur while staying in 0..=1.
    let clean_c_sum: f32 = clean.visemes.iter().filter(|k| k.viseme == VisemeId::PP as u8).map(|k| k.weight).sum();
    let slurred_c_sum: f32 = slurred.visemes.iter().filter(|k| k.viseme == VisemeId::PP as u8).map(|k| k.weight).sum();
    assert!(slurred_c_sum < clean_c_sum, "slurred PP viseme weight should decrease: {slurred_c_sum} vs {clean_c_sum}");
}

#[test]
fn viseme_mapping_covers_all_phones_and_fifteen_ids() {
    let all_phones = [
        Phone::Rest,
        Phone::P,
        Phone::B,
        Phone::M,
        Phone::F,
        Phone::V,
        Phone::Th,
        Phone::D,
        Phone::T,
        Phone::K,
        Phone::G,
        Phone::H,
        Phone::Ch,
        Phone::Chy,
        Phone::Dzh,
        Phone::Dzhy,
        Phone::Sh,
        Phone::Zh,
        Phone::S,
        Phone::Z,
        Phone::Ts,
        Phone::N,
        Phone::Ny,
        Phone::L,
        Phone::Ly,
        Phone::R,
        Phone::A,
        Phone::E,
        Phone::I,
        Phone::Y,
        Phone::O,
        Phone::U,
    ];
    let mut seen = BTreeSet::new();
    for p in all_phones {
        let id = sound_to_viseme(p);
        assert!(id < VisemeId::COUNT as u8, "out-of-range viseme {id} for {p:?}");
        seen.insert(id);
    }
    assert_eq!(seen.len(), VisemeId::COUNT, "expected all 15 visemes 0..=14 reachable, got {seen:?}");
    assert_eq!(sound_to_viseme(Phone::Rest), 0);
    assert_eq!(sound_to_viseme(Phone::M), 1);
    assert_eq!(sound_to_viseme(Phone::F), 2);
    assert_eq!(sound_to_viseme(Phone::Th), 3);
    assert_eq!(sound_to_viseme(Phone::D), 4);
    assert_eq!(sound_to_viseme(Phone::K), 5);
    assert_eq!(sound_to_viseme(Phone::Sh), 6);
    assert_eq!(sound_to_viseme(Phone::S), 7);
    assert_eq!(sound_to_viseme(Phone::N), 8);
    assert_eq!(sound_to_viseme(Phone::R), 9);
    assert_eq!(sound_to_viseme(Phone::A), 10);
    assert_eq!(sound_to_viseme(Phone::E), 11);
    assert_eq!(sound_to_viseme(Phone::I), 12);
    assert_eq!(sound_to_viseme(Phone::O), 13);
    assert_eq!(sound_to_viseme(Phone::U), 14);
}

#[test]
fn adversarial_inputs_stay_finite_and_panic_free() {
    let weird = ErisSpeechPacket {
        text: "Test... maybe!".into(),
        speaker_seed: u64::MAX,
        feels: [f32::NAN, f32::INFINITY, -2.0, 5.0, f32::NEG_INFINITY, 0.4, f32::NAN],
        pace: f32::NAN,
        pitch: f32::INFINITY,
        slurry: f32::NAN,
        breath: f32::INFINITY,
        volume: f32::NEG_INFINITY,
        duration_s: -1.0,
    };
    let utt = PreparedUtterance::prepare(&weird, FPS);
    assert_utterance_finite(&utt, "weird");
    assert!(utt.frame_at(f32::NAN).is_some());
    assert!(utt.viseme_at(f32::INFINITY).is_some());

    let empty = PreparedUtterance::prepare(&ErisSpeechPacket { text: "...!".into(), ..Default::default() }, FPS);
    assert_utterance_finite(&empty, "empty");
    let bad_fps = PreparedUtterance::prepare(&weird, f32::NAN);
    assert!(bad_fps.frames.is_empty());

    let mut stage = TurnStage::new(7);
    stage.set_utterance(Some(utt));
    let sf = stage.step(
        f32::NAN,
        true,
        Vec3::new(f32::NAN, f32::INFINITY, -1.0),
        weird.feels,
    );
    assert_stage_finite(&sf, "adversarial_stage");
}
