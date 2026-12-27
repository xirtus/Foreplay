//! End-to-end closed-loop demo of the Eris Living World stack:
//! `World` + `MediaWorld` (Radio/TV/Eristagram/Ads/Memes) + `StreetHourBook` (`M1`)
//! + `WorldBus` (`CarCrumple` -> physiology/motion/audio/bad-hour/news)
//! + `TalkSession` + `overhear` eavesdropping twists
//! + `ursula_wire` (3-tier audio budget + `npc_markup` + JSON payload).
//!
//! Run: `cargo run --release -p foreplay-eris --example eris_live_day`

use foreplay_eris::living::hours::StreetHourBook;
use foreplay_eris::living::life::{DAY, Id};
use foreplay_eris::living::media::MediaWorld;
use foreplay_eris::living::talk::{TalkSession, TopicContext, TopicRing, overhear, pick_topic};
use foreplay_eris::living::ursula_wire::{
    SpeechAudioBudget, UrsulaProsodyPayload, to_npc_markup_with_payload, to_people_voices_csv,
    to_ursula_json,
};
use foreplay_eris::living::world_bus::{
    PhysicalIncident, WorldBus, build_frame, state_checksum,
};
use foreplay_eris::living::World;

fn main() {
    let seed = 7u64;
    let mut world = World::small(seed);
    world.rules.keeps = Some(5);
    let mut media = MediaWorld::for_world(&world, seed);
    let mut hours = StreetHourBook::new();
    let mut budget = SpeechAudioBudget::new();

    for _ in 0..30 {
        world.advance(DAY);
        media.ingest_world_events(&world, 3);
        media.daily_step();
    }

    let living: Vec<Id> = (0..world.beings.len() as Id)
        .filter(|&id| world.is_person(id) && world.beings[id as usize].alive)
        .collect();
    let (driver, other, eavesdropper) = (living[0], living[1], living[2]);
    let place = world.beings[driver as usize].at;
    let road = 0u32;

    // 1. Physical incident (foreplay-crumple + coolant leak) feeds straight back into Eris.
    let mut bus = WorldBus::new();
    let receipt = bus.ingest_incident(
        &mut world,
        &mut media,
        &mut hours,
        PhysicalIncident::CarCrumple {
            road,
            place,
            driver,
            other: Some(other),
            speed_kmh: 58.0,
            coolant_leaked: true,
        },
    );

    println!("=== Eris Living World: One Closed-Loop Day (seed {seed}) ===");
    println!(
        "[INCIDENT] CarCrumple ev={} meme={:?} post={:?} coolant_spilled={} road_hour_bin={:?}",
        receipt.event_id,
        receipt.meme_id,
        receipt.feed_post_id,
        receipt.coolant_spilled,
        hours.worst_hour_for_road(road)
    );

    // 2. Radio/TV bulletin from real town events (cacheable broadcast tier).
    if let Some(tv_id) = media.outlets.get(1).map(|o| o.id)
        && let Some(news) = media.news_bulletin(&world, tv_id)
    {
        let route = budget.route(&news, 12.0, 0.0, false);
        println!("[TV:{:?}] {}", route.tier, news.text);
    }
    if let Some(post) = media.feed.last() {
        let card = media.format_phone_feed_card(post, &world);
        println!(
            "[ERISTAGRAM] {} ({}) {} [likes={} shares={}]",
            card.author_name, card.handle, card.caption, card.likes, card.shares
        );
    }

    // 3. Multi-turn street conversation + physical eavesdropping twist + Ursula speech wire.
    let mut ring = TopicRing::default();
    let meme_ref = media.active_memes.last().map(|m| (m.id, m.line.as_str(), false));
    let ctx = TopicContext {
        bad_hour: hours.worst_hour_for_road(road).map(|(b, _)| (place, b)),
        meme: meme_ref,
        outlet: media.outlets.first().map(|o| (o.id, o.name.as_str())),
        recent_event: None,
        place: Some(place),
    };
    let (act, src, hint) = pick_topic(&world, driver, other, &ctx, &mut ring, seed ^ 101);
    let mut session = TalkSession::new(&world, driver, other, act, src, hint, seed ^ 101);
    let line_ctx = ctx.as_line_context();
    let _hook = session.next_line(&world, &line_ctx, seed ^ 102);

    if let Some(line) = session.next_line(&world, &line_ctx, seed ^ 103) {
        let route = budget.route(&line, 4.5, 0.0, false);
        let payload = UrsulaProsodyPayload::from_line(&line);
        let markup = to_npc_markup_with_payload(&line, &payload);
        let json = to_ursula_json(&line, &payload);
        println!("[STREET:{:?}] {}", route.tier, line.text);
        println!("[URSULA_MARKUP] {markup}");
        let csv = to_people_voices_csv(&line);
        let csv_rows = csv.lines().count().saturating_sub(1);
        println!("[PEOPLE_VOICES_CSV] {csv_rows} ARPAbet rows (first: {})", csv.lines().nth(1).unwrap_or(""));
        println!("[URSULA_JSON_BYTES] {} B (lowpass={:.0} Hz)", json.len(), route.occlusion_lowpass_hz);

        if let Some(oh) = overhear(&world, eavesdropper, &line, 11.0, 14.0, seed ^ 202) {
            println!("[OVERHEARD:{:?}] {}", oh.twist, oh.heard_text);
        }
    }

    // 4. Unified WorldBus frame (capped at HERO_CAP = 64) + M3 lockstep checksum.
    let p = world.position(driver);
    let focus = [p.x, p.y];
    let frame = build_frame(&world, &media, &hours, &[session], focus, 250.0, 14.5);
    let checksum = state_checksum(&world, &media, &hours);
    if let Some(p) = frame.physiology.iter().find(|p| p.id == driver) {
        println!(
            "[PHYSIOLOGY] driver HR={:.1} bpm adrenaline={:.2} breath={:.1}/min pain={:.2}",
            p.target_hr_bpm, p.adrenaline, p.breath_rate, p.pain
        );
    }
    println!(
        "[WORLDBUS] motion={} physiology={} audio={} warnings={} checksum=0x{checksum:016x}",
        frame.motion.len(),
        frame.physiology.len(),
        frame.audio.len(),
        frame.street_warnings.len()
    );
}
