//! Factory verifier CLI for the Eris living-world communication stack:
//! - Plain 8-slot bad-hour memory (`hours`) + herd synchrony fix (`M1`)
//! - Emergent `SpeechAct` realizer + `TalkSession` + eavesdropping (`talk`)
//! - Radio/TV/Eristagram media, paid commercials, memes & backlash (`media`)
//! - Strict money conservation, factual traceability, repetition rate, and `pack` budget
//!
//! Run: `cargo run --release -p foreplay-eris --bin talk_audit`

use foreplay_eris::living::circles::Values;
use foreplay_eris::living::hours::{HerdStrategy, StreetHourBook, run_watering_hole_experiment};
use foreplay_eris::living::life::{DAY, Id};
use foreplay_eris::living::media::MediaWorld;
use foreplay_eris::living::talk::{
    TalkSession, TopicContext, TopicRing, overhear, pick_topic,
};
use foreplay_eris::living::voice::{BadHourMemory, ClaimSource, SpeakLine};
use foreplay_eris::living::{Purse, World};
use std::collections::HashMap;
use std::process::ExitCode;
use std::time::Instant;

fn total_money(world: &World, media: &MediaWorld) -> i64 {
    let people: i64 = world.folk.iter().map(|p| p.money).sum();
    let firms: i64 = world.firms.iter().map(|f| f.cash).sum();
    let towns: i64 = world.town_cash.iter().copied().sum();
    people + firms + towns + world.outside + media.total_tills()
}

fn claim_is_traced(world: &World, media: &MediaWorld, src: ClaimSource) -> bool {
    match src {
        ClaimSource::Event(eid) => (eid as usize) < world.book.events.len(),
        ClaimSource::Hearsay { event, .. } => (event as usize) < world.book.events.len(),
        ClaimSource::BadHour { place, hour_bin } => {
            (place as usize) < world.land.places.len() && usize::from(hour_bin) < 8
        }
        ClaimSource::MarketPrice { town, price_cents } => {
            (town as usize) < world.markets.len() && world.food_price(town) == price_cents
        }
        ClaimSource::Meme(mid) => media.meme(mid).is_some(),
        ClaimSource::PlaceState(place) => (place as usize) < world.land.places.len(),
        ClaimSource::AmbientState => true,
    }
}

fn main() -> ExitCode {
    let t0 = Instant::now();
    let seed = 7u64;
    let days = 90u32;

    // 1. Verify plain 8-byte bad-hour memory + M1 herd subwindow fix (12 seeds).
    let seeds: Vec<u64> = (1..=12).collect();
    let r_none = run_watering_hole_experiment(&seeds, HerdStrategy::None);
    let r_indiv = run_watering_hole_experiment(&seeds, HerdStrategy::Individual);
    let r_sync = run_watering_hole_experiment(&seeds, HerdStrategy::SharedSync);
    let r_sub4 = run_watering_hole_experiment(
        &seeds,
        HerdStrategy::SharedSubwindows {
            groups: 4,
            jitter_hours: 1.5,
        },
    );
    let bad_hour_ok = std::mem::size_of::<BadHourMemory>() == 8
        && r_indiv.adaptive_pct < r_none.adaptive_pct
        && r_sub4.adaptive_pct <= 25.0
        && r_sub4.adaptive_pct < r_sync.adaptive_pct;

    // 2. Simulate 90-day living town with media, ads, Eristagram, and bad-hour street lore.
    let mut world = World::small(seed);
    world.rules.keeps = Some(5);
    let mut media = MediaWorld::for_world(&world, seed);
    let money_before = total_money(&world, &media);

    let mut street_hours = StreetHourBook::new();
    let mut sample_headline: Option<SpeakLine> = None;
    let mut sample_post: Option<String> = None;
    let mut sample_quote: Option<String> = None;
    let mut ads_bought = 0usize;

    let radio_id = media
        .outlets
        .first()
        .map(|o| o.id)
        .unwrap_or_default();
    let tv_id = media
        .outlets
        .get(1)
        .map(|o| o.id)
        .unwrap_or(radio_id);

    for day in 0..days {
        world.advance(DAY);
        media.ingest_world_events(&world, 4);
        media.daily_step();

        if day % 15 == 10 && !world.firms.is_empty() {
            let fi = (day as usize / 15) % world.firms.len();
            let place = world.firms[fi].place;
            let cost = 2_500;
            if world.firms[fi].cash >= cost {
                let copy = format!(
                    "Best deal in town at {}!",
                    world.land.places[place as usize].name
                );
                if media
                    .buy_ad(
                        &mut world,
                        Purse::Firm(fi as u32),
                        radio_id,
                        copy,
                        Some(place),
                        Values([0.2, 0.6, 0.0, 0.0, 0.3, 0.1]),
                        cost,
                    )
                    .is_ok()
                {
                    ads_bought += 1;
                }
            }
        }

        if day == 30 {
            sample_headline = media.news_bulletin(&world, tv_id);
        }
        if day == 45 && !world.land.places.is_empty() {
            street_hours.record_incident(0, 21.0, 0.85);
            street_hours.record_incident(0, 21.5, 0.65);
        }
        street_hours.decay_all(0.95);
    }

    let money_after = total_money(&world, &media);
    let money_delta = money_after - money_before;

    if let Some(p) = media.feed.last() {
        sample_post = Some(p.caption.clone());
    }
    if let Some(m) = media.active_memes.last() {
        sample_quote = Some(MediaWorld::mutate_quote(&m.line, seed ^ 99));
    }

    // 3. Audit 360 emergent exchanges for repetition & 100% ClaimSource traceability.
    let living: Vec<Id> = (0..world.beings.len() as Id)
        .filter(|&id| world.is_person(id) && world.beings[id as usize].alive)
        .collect();
    let mut rings: HashMap<(Id, Id), TopicRing> = HashMap::new();
    let mut last_line: HashMap<(Id, Id), String> = HashMap::new();
    let mut total_lines = 0usize;
    let mut repeated_consecutive = 0usize;
    let mut traced_lines = 0usize;
    let mut sample_lines: Vec<String> = Vec::new();
    let mut overheard_twists = 0usize;

    let bad_place = world
        .land
        .places
        .iter()
        .enumerate()
        .find(|(_, p)| p.name.contains("Loose") || p.name.contains("Grocery") || p.name.contains("Diner"))
        .map(|(i, _)| i as u32);
    let bad_hour = bad_place.zip(street_hours.worst_hour_for_road(0).map(|(b, _)| b));
    let meme_ref = media.active_memes.last().map(|m| (m.id, m.line.as_str(), false));
    let outlet_ref = media.outlets.first().map(|o| (o.id, o.name.as_str()));

    let pairs = living.len().min(20);
    for i in 0..pairs {
        let a = living[i];
        let b = living[(i + 1) % living.len()];
        if a == b {
            continue;
        }
        let ring = rings.entry((a, b)).or_default();
        for round in 0..18u64 {
            let s = seed ^ ((i as u64) << 16) ^ (round << 4) ^ 0x55AA;
            let ctx = TopicContext {
                bad_hour,
                meme: meme_ref,
                outlet: outlet_ref,
                recent_event: None,
                place: None,
            };
            let (act, src, hint) = pick_topic(&world, a, b, &ctx, ring, s);
            let mut session = TalkSession::new(&world, a, b, act, src, hint, s);
            let line_ctx = ctx.as_line_context();
            let _hook = session.next_line(&world, &line_ctx, s.wrapping_add(1));
            if let Some(line) = session.next_line(&world, &line_ctx, s.wrapping_add(2)) {
                total_lines += 1;
                if claim_is_traced(&world, &media, line.source) {
                    traced_lines += 1;
                }
                if last_line.get(&(a, b)).is_some_and(|prev| prev == &line.text) {
                    repeated_consecutive += 1;
                }
                last_line.insert((a, b), line.text.clone());

                if sample_lines.len() < 4 {
                    sample_lines.push(line.text.clone());
                }
                if living.len() > 3 {
                    let eaves = living[(i + 2) % living.len()];
                    if let Some(oh) = overhear(&world, eaves, &line, 11.0, 14.0, s ^ 77)
                        && oh.twist != foreplay_eris::inner::Twist::None
                    {
                        overheard_twists += 1;
                    }
                }
            }
        }
    }

    let repeat_pct = if total_lines > 0 {
        (repeated_consecutive as f64 / total_lines as f64) * 100.0
    } else {
        100.0
    };
    let trace_pct = if total_lines > 0 {
        (traced_lines as f64 / total_lines as f64) * 100.0
    } else {
        0.0
    };

    // 4. Verify `pack` byte budget stays well under 800 B/person after 90 days.
    let mut pack_bytes = 0usize;
    for &id in &living {
        pack_bytes += world.pack(id).len();
    }
    let book_bytes = world.pack_book().len();
    let bytes_per_person = if !living.is_empty() {
        (pack_bytes + book_bytes) / living.len()
    } else {
        0
    };

    let elapsed_s = t0.elapsed().as_secs_f64();
    let json_mode = std::env::args().any(|a| a == "--json");
    let ok = bad_hour_ok
        && money_delta == 0
        && repeat_pct < 1.0
        && traced_lines == total_lines
        && total_lines >= 100
        && media.active_memes.len() <= 32
        && bytes_per_person <= 800;

    if json_mode {
        println!(
            "{{\"pass\":{ok},\"bad_hour_bytes\":{},\"watering_hole\":{{\"none\":[{:.2},{:.2},{:.2}],\"individual\":[{:.2},{:.2},{:.2}],\"shared_sync\":[{:.2},{:.2},{:.2}],\"subwindows_4\":[{:.2},{:.2},{:.2}]}},\"talk_lines\":{total_lines},\"repeat_pct\":{repeat_pct:.3},\"trace_pct\":{trace_pct:.2},\"overheard_twists\":{overheard_twists},\"ads_bought\":{ads_bought},\"active_memes\":{},\"feed_posts\":{},\"money_delta_cents\":{money_delta},\"pack_bytes_per_person\":{bytes_per_person},\"elapsed_s\":{elapsed_s:.3}}}",
            std::mem::size_of::<BadHourMemory>(),
            r_none.dusk_pct, r_none.dawn_pct, r_none.adaptive_pct,
            r_indiv.dusk_pct, r_indiv.dawn_pct, r_indiv.adaptive_pct,
            r_sync.dusk_pct, r_sync.dawn_pct, r_sync.adaptive_pct,
            r_sub4.dusk_pct, r_sub4.dawn_pct, r_sub4.adaptive_pct,
            media.active_memes.len(),
            media.feed.len(),
        );
        return if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }

    println!("=== Eris Living World `talk_audit` (90 days, seed {seed}) ===");
    println!("BadHourMemory size   : {} B (budget == 8 B)", std::mem::size_of::<BadHourMemory>());
    println!(
        "Watering-hole 12-seed: None {:.1}/{:.1}/{:.1}% | Indiv {:.1}/{:.1}/{:.1}% | Sync {:.1}/{:.1}/{:.1}% | Sub4 {:.1}/{:.1}/{:.1}%",
        r_none.dusk_pct, r_none.dawn_pct, r_none.adaptive_pct,
        r_indiv.dusk_pct, r_indiv.dawn_pct, r_indiv.adaptive_pct,
        r_sync.dusk_pct, r_sync.dawn_pct, r_sync.adaptive_pct,
        r_sub4.dusk_pct, r_sub4.dawn_pct, r_sub4.adaptive_pct,
    );
    println!(
        "Talk exchanges       : {total_lines} lines | consecutive repeat {repeat_pct:.2}% (<1%) | traced {trace_pct:.1}% (100%) | overheard twists {overheard_twists}"
    );
    println!(
        "Media & economy      : ads_bought={ads_bought} | active_memes={}/32 | feed_posts={} | money_delta={money_delta} cents (==0)",
        media.active_memes.len(),
        media.feed.len()
    );
    println!("Pack bytes / person  : {bytes_per_person} B (person + book, budget <= 800 B)");
    println!("Elapsed              : {elapsed_s:.2} s (budget < 10 s)");
    println!();
    if let Some(h) = &sample_headline {
        println!("[TV]     {}", h.text);
    }
    if let Some(p) = &sample_post {
        println!("[GRAM]   {p}");
    }
    if let Some(q) = &sample_quote {
        println!("[MEME]   {q}");
    }
    for l in &sample_lines {
        println!("[STREET] {l}");
    }

    if ok {
        println!("PASS: all talk_audit gates green.");
        ExitCode::SUCCESS
    } else {
        println!(
            "FAIL: bad_hour_ok={bad_hour_ok} money_delta={money_delta} repeat_pct={repeat_pct:.2} traced={traced_lines}/{total_lines} memes={} bpp={bytes_per_person}",
            media.active_memes.len()
        );
        ExitCode::FAILURE
    }
}
