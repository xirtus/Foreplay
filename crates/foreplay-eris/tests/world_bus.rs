// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use bevy_math::Vec2;
use foreplay_eris::living::hours::StreetHourBook;
use foreplay_eris::living::life::{DAY, HOUR, Id, MINUTE, hour};
use foreplay_eris::living::love::Close;
use foreplay_eris::living::media::MediaWorld;
use foreplay_eris::living::stuff::{Spot, Stuff};
use foreplay_eris::living::talk::TalkSession;
use foreplay_eris::living::voice::{BadHourMemory, ClaimSource, SpeechAct};
use foreplay_eris::living::world::World;
use foreplay_eris::living::world_bus::{
    DuoIntent, HERO_CAP, PhysicalIncident, WorldBus, build_frame, state_checksum,
};

fn first_two_living_people(world: &World) -> (Id, Id) {
    let living: Vec<Id> = (0..world.beings.len() as Id)
        .filter(|&id| world.is_person(id) && world.beings[id as usize].alive)
        .collect();
    assert!(living.len() >= 2, "expected at least two living people");
    (living[0], living[1])
}

#[test]
fn closed_loop_crumple_flame_coolant_bad_hour_eristagram_radio_drives() {
    let mut world = World::small(42);
    world.advance(14 * HOUR + 30 * MINUTE);
    let game_hour = hour(world.now);
    let expected_bin = BadHourMemory::bin_of(game_hour) as u8;
    assert_eq!(expected_bin, 4, "14:30 should fall in 12:00-15:00 bin 4");

    let mut media = MediaWorld::for_world(&world, 42);
    let mut hours = StreetHourBook::new();
    let mut bus = WorldBus::new();

    let (driver, other) = first_two_living_people(&world);
    let victim = (0..world.beings.len() as Id)
        .find(|&id| world.is_person(id) && world.beings[id as usize].alive && id != driver && id != other)
        .expect("expected third living person");
    let crash_place = world.beings[driver as usize].at;
    let crash_road = world.land.places[crash_place as usize].road;
    let fire_place = (0..world.land.places.len() as u32)
        .find(|&p| world.land.places[p as usize].road != crash_road)
        .unwrap_or(crash_place);
    let fire_road = world.land.places[fire_place as usize].road;

    let dpos = world.position(driver);
    let focus = [dpos.x, dpos.y];
    let baseline = build_frame(&world, &media, &hours, &[], focus, 5000.0, game_hour);
    let base_phys = baseline
        .physiology
        .iter()
        .find(|p| p.id == driver)
        .copied()
        .expect("driver should be in baseline frame");

    // 1. Car crumple with coolant leak.
    let r_crash = bus.ingest_incident(
        &mut world,
        &mut media,
        &mut hours,
        PhysicalIncident::CarCrumple {
            road: crash_road,
            place: crash_place,
            driver,
            other: Some(other),
            speed_kmh: 92.0,
            coolant_leaked: true,
        },
    );
    assert!(r_crash.event_id > 0);
    assert_eq!(r_crash.road_updated, Some(crash_road));
    assert_eq!(r_crash.hour_bin, expected_bin);
    assert!(r_crash.coolant_spilled);
    assert!(r_crash.meme_id.is_some());
    assert!(r_crash.feed_post_id.is_some());
    assert!(
        world
            .lies_at(Spot::Road(crash_road))
            .iter()
            .any(|p| p.stuff == Stuff::Coolant),
        "coolant must land on Spot::Road"
    );
    assert!(
        hours.is_bad_hour(crash_road, game_hour, 0.5),
        "crash must mark StreetHourBook at exact game hour"
    );
    assert!(
        media.feed.iter().any(|p| p.about_event == Some(r_crash.event_id)),
        "crash must spawn Eristagram FeedPost"
    );
    assert!(
        media.active_memes.iter().any(|m| Some(m.id) == r_crash.meme_id),
        "crash must spawn breaking-news Meme"
    );

    // 2. Structure fire.
    let r_fire = bus.ingest_incident(
        &mut world,
        &mut media,
        &mut hours,
        PhysicalIncident::StructureFire {
            place: fire_place,
            road: Some(fire_road),
            severity: 0.85,
        },
    );
    assert!(r_fire.event_id > r_crash.event_id);
    assert_eq!(r_fire.road_updated, Some(fire_road));
    assert_eq!(r_fire.hour_bin, expected_bin);
    assert!(!r_fire.coolant_spilled);
    assert!(r_fire.meme_id.is_some());
    assert!(r_fire.feed_post_id.is_some());
    let fire_post = media
        .feed
        .iter()
        .find(|p| p.about_event == Some(r_fire.event_id))
        .expect("fire feed post");
    assert!(fire_post.caption.to_lowercase().contains("fire"));

    // 3. Standalone coolant spill.
    let r_spill = bus.ingest_incident(
        &mut world,
        &mut media,
        &mut hours,
        PhysicalIncident::CoolantSpill {
            place: fire_place,
            road: Some(fire_road),
            much: 750.0,
        },
    );
    assert!(r_spill.coolant_spilled);
    assert!(r_spill.meme_id.is_some());
    assert!(r_spill.feed_post_id.is_some());
    assert!(
        world
            .lies_at(Spot::At(fire_place))
            .iter()
            .any(|p| p.stuff == Stuff::Coolant),
        "coolant spill must land on Spot::At"
    );

    // 4. Medical emergency.
    let r_med = bus.ingest_incident(
        &mut world,
        &mut media,
        &mut hours,
        PhysicalIncident::MedicalEmergency {
            who: victim,
            place: fire_place,
            severity: 0.78,
        },
    );
    assert!(r_med.event_id > r_spill.event_id);
    assert_eq!(r_med.hour_bin, expected_bin);
    assert!(r_med.meme_id.is_some());
    assert!(r_med.feed_post_id.is_some());

    // Start live conversation about the crash so both dialogue and radio audio fire.
    let session = TalkSession::new(
        &world,
        driver,
        other,
        SpeechAct::Gossip {
            event: r_crash.event_id,
            twisted: false,
        },
        ClaimSource::Event(r_crash.event_id),
        Some("crash".to_string()),
        99,
    );
    let frame = build_frame(&world, &media, &hours, &[session], focus, 5000.0, game_hour);

    let after_phys = frame
        .physiology
        .iter()
        .find(|p| p.id == driver)
        .copied()
        .expect("driver should remain prioritized in frame");
    let after_motion = frame
        .motion
        .iter()
        .find(|m| m.id == driver)
        .copied()
        .expect("driver motion drive missing");

    println!(
        "driver HR: {:.1} -> {:.1} bpm | adren: {:.2} -> {:.2} | impair: {:?} | audio: {} | warnings: {} | recent_posts: {}",
        base_phys.target_hr_bpm,
        after_phys.target_hr_bpm,
        base_phys.adrenaline,
        after_phys.adrenaline,
        after_motion.impairment,
        frame.audio.len(),
        frame.street_warnings.len(),
        frame.media_posts_recent,
    );

    assert!(
        after_phys.target_hr_bpm > base_phys.target_hr_bpm + 25.0 && after_phys.target_hr_bpm > 100.0,
        "crash trauma must sharply elevate heart rate"
    );
    assert!(after_phys.adrenaline > 0.40, "crash must spike adrenaline");
    assert!(after_phys.breath_rate > base_phys.breath_rate);
    assert!(after_phys.pain > 0.25);
    assert!(after_phys.blood_loss_hint > 0.15);
    assert!(
        after_motion.impairment[..3].iter().any(|&v| v > 0.15),
        "crash injury must drive leg/arm/back impairment"
    );
    assert!(after_motion.talks);
    assert_eq!(after_motion.look_at, Some(other));

    assert!(
        frame
            .audio
            .iter()
            .any(|a| a.source_id == driver && matches!(a.line.act, SpeechAct::Gossip { .. })),
        "active TalkSession must emit conversational AudioDrive"
    );
    assert!(
        frame
            .audio
            .iter()
            .any(|a| matches!(a.line.act, SpeechAct::NewsHeadline { .. })),
        "breaking incident Meme must emit radio/news AudioDrive"
    );
    assert!(
        frame.street_warnings.iter().any(|&(r, b, risk)| r == crash_road && b == expected_bin && risk > 0.5),
        "street_warnings must include crash road at active hour bin"
    );
    assert!(
        frame.street_warnings.iter().any(|&(r, _, _)| r == fire_road),
        "street_warnings must include fire/spill road"
    );
    assert!(frame.media_posts_recent >= 4);
    assert_eq!(bus.incidents_ingested, 4);
}

#[test]
fn hero_cap_enforced_with_over_200_beings() {
    let mut world = World::small(7);
    let town_home = world.beings[0].at;
    for _ in 0..230 {
        world.person(0, Some(town_home));
    }
    let center = world.land.places[town_home as usize].pos;
    let total_near = world.near(center, 5000.0).len();
    assert!(
        total_near > 200,
        "expected > 200 beings within radius, got {total_near}"
    );

    let media = MediaWorld::for_world(&world, 7);
    let hours = StreetHourBook::new();
    let (speaker, listener) = first_two_living_people(&world);
    let session = TalkSession::new(
        &world,
        speaker,
        listener,
        SpeechAct::SmallTalk,
        ClaimSource::AmbientState,
        None,
        12,
    );

    let frame = build_frame(
        &world,
        &media,
        &hours,
        &[session],
        [center.x, center.y],
        5000.0,
        12.0,
    );
    println!(
        "hero_cap test: total_near={total_near} -> motion={} physiology={} audio={} (cap={HERO_CAP})",
        frame.motion.len(),
        frame.physiology.len(),
        frame.audio.len(),
    );

    assert_eq!(frame.motion.len(), HERO_CAP);
    assert_eq!(frame.physiology.len(), HERO_CAP);
    assert!(frame.motion.len() <= HERO_CAP);
    assert!(frame.physiology.len() <= HERO_CAP);
    assert!(frame.audio.len() <= HERO_CAP);
    assert!(
        frame.motion.iter().any(|m| m.id == speaker && m.talks),
        "active session speaker must be prioritized inside HERO_CAP"
    );
    assert!(
        frame.audio.iter().any(|a| a.source_id == speaker),
        "active session speaker must receive AudioDrive inside HERO_CAP"
    );
}

fn simulate_client(seed: u64, extra_incident: bool) -> (u64, u64, u64) {
    let mut world = World::small(seed);
    let mut media = MediaWorld::for_world(&world, seed);
    let mut hours = StreetHourBook::new();
    let mut bus = WorldBus::new();

    let (driver, other) = first_two_living_people(&world);
    let place = world.beings[driver as usize].at;
    let road = world.land.places[place as usize].road;

    let mut day0 = 0;
    let mut day30 = 0;
    for day in 0..60 {
        if day == 0 {
            day0 = state_checksum(&world, &media, &hours);
        }
        world.advance(DAY);
        media.daily_step();
        hours.decay_all(0.92);

        match day {
            5 => {
                bus.ingest_incident(
                    &mut world,
                    &mut media,
                    &mut hours,
                    PhysicalIncident::CarCrumple {
                        road,
                        place,
                        driver,
                        other: Some(other),
                        speed_kmh: 68.0,
                        coolant_leaked: true,
                    },
                );
            }
            17 => {
                bus.ingest_incident(
                    &mut world,
                    &mut media,
                    &mut hours,
                    PhysicalIncident::StructureFire {
                        place,
                        road: Some(road),
                        severity: 0.65,
                    },
                );
            }
            33 => {
                bus.ingest_incident(
                    &mut world,
                    &mut media,
                    &mut hours,
                    PhysicalIncident::CoolantSpill {
                        place,
                        road: Some(road),
                        much: 420.0,
                    },
                );
            }
            49 => {
                bus.ingest_incident(
                    &mut world,
                    &mut media,
                    &mut hours,
                    PhysicalIncident::MedicalEmergency {
                        who: other,
                        place,
                        severity: 0.55,
                    },
                );
            }
            _ => {}
        }

        if day == 29 {
            day30 = state_checksum(&world, &media, &hours);
        }
    }

    if extra_incident {
        bus.ingest_incident(
            &mut world,
            &mut media,
            &mut hours,
            PhysicalIncident::CoolantSpill {
                place,
                road: Some(road),
                much: 50.0,
            },
        );
    }

    let day60 = state_checksum(&world, &media, &hours);
    (day0, day30, day60)
}

#[test]
fn m3_lockstep_two_client_checksum_determinism_60_days() {
    let a = simulate_client(2026, false);
    let b = simulate_client(2026, false);
    let diverged = simulate_client(2026, true);

    println!(
        "M3 checksums: day0=0x{:016x} day30=0x{:016x} day60_A=0x{:016x} day60_B=0x{:016x} diverged=0x{:016x}",
        a.0, a.1, a.2, b.2, diverged.2
    );

    assert_eq!(a.0, b.0, "day 0 checksum must match");
    assert_eq!(a.1, b.1, "day 30 checksum must match");
    assert_eq!(a.2, b.2, "day 60 checksum must be bit-identical across clients");
    assert_ne!(a.2, diverged.2, "single diverging incident must alter checksum");
}

#[test]
fn duo_intent_mirrors_love_close_and_exact_hour_binning() {
    let pairs = [
        (Close::HoldHands, DuoIntent::HoldHands),
        (Close::Dance, DuoIntent::Dance),
        (Close::Kiss, DuoIntent::Kiss),
        (Close::Cuddle, DuoIntent::Cuddle),
        (Close::Asleep, DuoIntent::Asleep),
        (Close::Argue, DuoIntent::Argue),
        (Close::Comfort, DuoIntent::Comfort),
    ];
    for (close, intent) in pairs {
        assert_eq!(DuoIntent::from(close), intent);
    }

    let mut world = World::small(19);
    let mut media = MediaWorld::for_world(&world, 19);
    let mut hours = StreetHourBook::new();
    let mut bus = WorldBus::new();

    world.advance(3 * HOUR + 15 * MINUTE);
    let place = world.beings[0].at;
    let road = world.land.places[place as usize].road;
    let r1 = bus.ingest_incident(
        &mut world,
        &mut media,
        &mut hours,
        PhysicalIncident::CoolantSpill {
            place,
            road: Some(road),
            much: 300.0,
        },
    );
    assert_eq!(r1.hour_bin, 1);

    world.advance(19 * HOUR + 30 * MINUTE); // 22:45
    let r2 = bus.ingest_incident(
        &mut world,
        &mut media,
        &mut hours,
        PhysicalIncident::StructureFire {
            place,
            road: Some(road),
            severity: 0.7,
        },
    );
    assert_eq!(r2.hour_bin, 7);
    assert_eq!(world.near(Vec2::ZERO, 0.0).len(), 0);
}

#[test]
fn route_audio_frame_dedups_utterances_emits_visemes_and_flags_interrupts() {
    use foreplay_eris::living::story::What;
    use foreplay_eris::living::ursula_wire::{AcousticLod, SpeechAudioBudget};
    use foreplay_eris::living::world_bus::{is_interrupt_event, route_audio_frame};
    use std::collections::BTreeSet;

    assert!(is_interrupt_event(What::Fought));
    assert!(is_interrupt_event(What::Crashed));
    assert!(is_interrupt_event(What::Arrested));
    assert!(!is_interrupt_event(What::Friends));

    let mut world = World::small(13);
    world.rules.keeps = Some(5);
    let mut media = MediaWorld::for_world(&world, 13);
    let mut hours = StreetHourBook::new();
    let mut bus = WorldBus::new();

    world.advance(3 * DAY);
    let driver = (0..world.beings.len() as u32)
        .find(|&id| world.is_person(id) && world.beings[id as usize].alive)
        .expect("living person");
    let place = world.beings[driver as usize].at;
    let _ = bus.ingest_incident(
        &mut world,
        &mut media,
        &mut hours,
        PhysicalIncident::CarCrumple {
            road: 0,
            place,
            driver,
            other: None,
            speed_kmh: 62.0,
            coolant_leaked: true,
        },
    );

    let focus = [world.position(driver).x, world.position(driver).y];
    let frame = build_frame(&world, &media, &hours, &[], focus, 250.0, 14.5);
    assert!(!frame.audio.is_empty(), "expected news audio after crash");
    // Listen right beside the first audio source (Hero LOD), and verify >45 m is culled.
    let listen_pos = frame.audio[0].at;

    let mut budget = SpeechAudioBudget::new();
    let mut seen = BTreeSet::new();
    let far = route_audio_frame(&frame, &mut budget, [listen_pos[0] + 100.0, listen_pos[1]], &mut BTreeSet::new());
    assert!(far.is_empty(), ">45 m must be culled");

    let routed_1 = route_audio_frame(&frame, &mut budget, listen_pos, &mut seen);
    assert!(!routed_1.is_empty());
    assert!(
        routed_1.iter().any(|r| r.interrupt),
        "crash news must flag interrupt=true; audio={:?}",
        frame.audio.iter().map(|a| (&a.line.text, a.interrupt, a.line.source)).collect::<Vec<_>>()
    );
    assert!(routed_1.iter().any(|r| {
        matches!(r.lod, AcousticLod::Hero | AcousticLod::Mid) && !r.visemes.is_empty()
    }));

    // Verify start-edge dedup suppresses calm non-interrupt repeats on frame 2.
    let mut calm_frame = frame.clone();
    for a in &mut calm_frame.audio {
        a.interrupt = false;
    }
    let mut calm_seen = BTreeSet::new();
    let first = route_audio_frame(&calm_frame, &mut budget, listen_pos, &mut calm_seen);
    let second = route_audio_frame(&calm_frame, &mut budget, listen_pos, &mut calm_seen);
    assert!(!first.is_empty());
    assert!(
        second.is_empty(),
        "start-edge dedup must suppress repeated utterance"
    );
}
