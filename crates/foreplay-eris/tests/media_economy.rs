use foreplay_eris::living::circles::Values;
use foreplay_eris::living::land::PlaceKind;
use foreplay_eris::living::life::DAY;
use foreplay_eris::living::media::{
    ExposureOutcome, MAX_ACTIVE_MEMES, MediaWorld, Meme, MemeImpression, MemeKind, OutletKind,
    PersonMediaState, age_bucket_of,
};
use foreplay_eris::living::story::What;
use foreplay_eris::living::voice::ClaimSource;
use foreplay_eris::living::{Purse, World};

fn total_money(world: &World, media: &MediaWorld) -> i64 {
    world.all_money() + media.total_tills()
}

#[test]
fn media_economy_90_day_simulation() {
    assert!(core::mem::size_of::<MemeImpression>() <= 8);
    assert!(core::mem::size_of::<PersonMediaState>() <= 24);

    let mut world = World::small(7);
    let mut media = MediaWorld::for_world(&world, 7);
    assert_eq!(media.outlets.len(), 3);
    assert!(media.outlets.iter().any(|o| o.kind == OutletKind::Radio));
    assert!(media.outlets.iter().any(|o| o.kind == OutletKind::Tv));
    assert!(media.outlets.iter().any(|o| o.kind == OutletKind::Eristagram));

    let radio_id = media
        .outlets
        .iter()
        .find(|o| o.kind == OutletKind::Radio)
        .unwrap()
        .id;
    let tv_id = media
        .outlets
        .iter()
        .find(|o| o.kind == OutletKind::Tv)
        .unwrap()
        .id;
    let gram_id = media
        .outlets
        .iter()
        .find(|o| o.kind == OutletKind::Eristagram)
        .unwrap()
        .id;

    let money_start = total_money(&world, &media);
    let diner = world
        .land
        .in_town(0, PlaceKind::Diner)
        .next()
        .expect("town has a diner");
    let diner_firm_idx = world
        .firms
        .iter()
        .position(|f| f.place == diner && !f.public)
        .expect("diner has a private firm");

    let mut expected_tills = 0i64;
    let mut ads_bought = 0u32;
    let mut ads_failed = 0u32;
    let mut tracked_ad = None;
    let mut headline_sample = String::new();
    let mut cacheable_bulletins = 0u32;

    // 90-day living-world loop with paid ads, event ingestion, news bulletins, and daily decay.
    let ad_bias = Values([0.2, 0.85, 0.15, 0.0, 0.35, 0.45]);
    for day in 0..90 {
        world.advance(DAY);
        media.ingest_world_events(&world, 5);

        if day % 15 == 0 {
            let cost = 2_500 + (day as i64) * 50;
            let outlet = if day % 30 == 0 { radio_id } else { tv_id };
            let copy = format!("Hot pie and bright lights at the diner, day {}", day + 1);
            let res = media.buy_ad(
                &mut world,
                Purse::Firm(diner_firm_idx as u32),
                outlet,
                copy,
                Some(diner),
                ad_bias,
                cost,
            );
            let id = res.expect("funded diner buys commercial");
            expected_tills += cost;
            ads_bought += 1;
            tracked_ad = Some(id);
            assert_eq!(total_money(&world, &media), money_start);
            assert_eq!(media.total_tills(), expected_tills);
        }

        // Deliberate insufficient-funds attempt: must return Err and move $0.
        if day % 20 == 5 {
            let broke_person = (0..world.beings.len() as u32)
                .filter(|&id| world.beings[id as usize].alive && world.is_person(id))
                .min_by_key(|&id| world.who(id).money)
                .unwrap();
            let before_person = world.who(broke_person).money;
            let before_till = media.total_tills();
            let huge_cost = before_person.max(0) + 50_000;
            let err = media.buy_ad(
                &mut world,
                Purse::Person(broke_person),
                gram_id,
                "I cannot afford this spot".into(),
                Some(diner),
                ad_bias,
                huge_cost,
            );
            assert!(err.is_err());
            assert_eq!(world.who(broke_person).money, before_person);
            assert_eq!(media.total_tills(), before_till);
            assert_eq!(total_money(&world, &media), money_start);
            ads_failed += 1;
        }

        if day % 10 == 0
            && let Some(line) = media.news_bulletin(&world, tv_id)
        {
            assert!(line.is_cacheable(), "news bulletin must be cacheable");
            assert!(matches!(line.source, ClaimSource::Meme(_)));
            assert!(!line.text.is_empty());
            assert!(line.duration_s >= 0.45);
            cacheable_bulletins += 1;
            headline_sample = line.text;
        }

        assert!(
            media.active_memes.len() <= MAX_ACTIVE_MEMES,
            "active memes exceeded cap on day {day}: {}",
            media.active_memes.len()
        );
        media.daily_step();
    }

    let money_end = total_money(&world, &media);
    let money_delta = money_end - money_start;
    assert_eq!(money_delta, 0, "exact integer money conservation failed");
    assert_eq!(media.total_tills(), expected_tills);
    assert!(ads_bought >= 6);
    assert!(ads_failed >= 4);
    assert!(cacheable_bulletins >= 9);
    assert!(media.active_memes.len() <= MAX_ACTIVE_MEMES);

    // Every event-sourced FeedPost must reference a real non-Nothing Book event.
    let event_posts: Vec<_> = media
        .feed
        .iter()
        .filter(|p| p.about_event.is_some())
        .collect();
    assert!(
        !event_posts.is_empty(),
        "expected Eristagram feed posts from real 90-day World events"
    );
    for post in &event_posts {
        let eid = post.about_event.unwrap();
        let ev = world.book.events[eid as usize];
        assert_ne!(
            ev.what,
            What::Nothing,
            "feed post {post:?} referenced missing/Nothing event {eid}"
        );
    }
    let event_posts_len = event_posts.len();
    let sample_post = event_posts.last().unwrap().caption.clone();
    assert!(tracked_ad.is_some());

    // Controlled audience checks on the live 90-day world: aligned/bored vs opposing skeptics.
    let alive: Vec<_> = (0..world.beings.len() as u32)
        .filter(|&id| world.beings[id as usize].alive && world.is_person(id))
        .collect();
    assert!(alive.len() >= 10);
    let target_ad_id = media
        .buy_ad(
            &mut world,
            Purse::Outside,
            gram_id,
            "Late-night waffles at the diner, only 4 dollars".into(),
            Some(diner),
            ad_bias,
            1_500,
        )
        .expect("outside sponsor buys ad");
    assert_eq!(total_money(&world, &media), money_start);

    // Shape two cohorts strictly on real Person fields for deterministic comparison.
    let split = alive.len() / 2;
    let aligned = &alive[..split];
    let skeptics = &alive[split..];
    for &id in aligned {
        let p = world.who_mut(id);
        p.values = Values([0.3, 0.9, 0.2, 0.1, 0.5, 0.6]);
        p.bored = 0.85;
        p.lonely = 0.4;
        p.drunk = 0.1;
    }
    for &id in skeptics {
        let p = world.who_mut(id);
        p.values = Values([-0.4, -0.95, -0.3, 0.0, -0.6, -0.7]);
        p.bored = 0.05;
        p.lonely = 0.05;
        p.drunk = 0.0;
    }

    let mut aligned_pos = 0usize;
    for &id in aligned {
        let out = media.expose_person(&world, id, target_ad_id, 0.45, 11);
        assert!(
            matches!(out, ExposureOutcome::Adopted | ExposureOutcome::Shared),
            "expected aligned/bored citizen {id} to adopt/share, got {out:?}"
        );
        let pull = media.demand_pull(id, diner);
        assert!(pull > 0.0, "expected positive demand_pull, got {pull}");
        aligned_pos += 1;
    }

    let mut skeptic_neg_or_ign = 0usize;
    for &id in skeptics {
        let out = media.expose_person(&world, id, target_ad_id, 0.0, 17);
        assert!(
            matches!(
                out,
                ExposureOutcome::Mocked | ExposureOutcome::Rejected | ExposureOutcome::Ignored
            ),
            "expected skeptic {id} to mock/reject/ignore, got {out:?}"
        );
        let pull = media.demand_pull(id, diner);
        assert!(pull <= 0.0, "expected non-positive skeptic pull, got {pull}");
        skeptic_neg_or_ign += 1;
    }
    let aligned_pct = 100.0 * aligned_pos as f32 / aligned.len() as f32;
    let skeptic_pct = 100.0 * skeptic_neg_or_ign as f32 / skeptics.len() as f32;

    // Ad fatigue: 8+ exposures must flip pull negative even on an aligned, bored citizen.
    let fatigue_person = aligned[0];
    let pull_after_1 = media.demand_pull(fatigue_person, diner);
    assert!(pull_after_1 > 0.0);
    let mut last_outcome = ExposureOutcome::Adopted;
    for step in 2..=10 {
        last_outcome = media.expose_person(&world, fatigue_person, target_ad_id, 0.35, 100 + step);
    }
    let pull_after_10 = media.demand_pull(fatigue_person, diner);
    assert_eq!(last_outcome, ExposureOutcome::Fatigued);
    assert!(
        pull_after_10 < 0.0,
        "expected ad fatigue (>=8 exposures) to flip pull negative, got {pull_after_10}"
    );

    // Cringe decay: once older crowds push meme_avg_age up, youth susceptibility & adoption drop.
    let youth = alive[1];
    world.who_mut(youth).age = 21;
    world.who_mut(youth).values = Values([0.0, 0.1, 0.0, 0.0, 0.0, 0.65]);
    world.who_mut(youth).bored = 0.45;
    let youth_trend = Meme {
        id: foreplay_eris::living::voice::MemeId(9_999),
        kind: MemeKind::Trend,
        outlet: Some(gram_id),
        poster: Some(youth),
        about_event: None,
        about_place: None,
        line: "Neon hairclips forever".into(),
        bias: Values([0.0, 0.1, 0.0, 0.0, 0.0, 0.65]),
        valence: 0.55,
        reach: 0.65,
        freshness: 0.9,
        peak_cool: 0.85,
        age_bucket: age_bucket_of(21),
        paid_by: None,
        exposures: 5,
        shares: 4,
        mocks: 0,
        mutated_from: None,
        exposed_scandal: false,
    };
    let s_young_crowd =
        MediaWorld::susceptibility(&world, youth, &youth_trend, 0.35, 1, age_bucket_of(21));
    let s_old_crowd =
        MediaWorld::susceptibility(&world, youth, &youth_trend, 0.35, 1, age_bucket_of(66));
    assert!(
        s_young_crowd > 0.2 && s_old_crowd < s_young_crowd - 0.5,
        "cringe decay failed: young_crowd={s_young_crowd}, old_crowd={s_old_crowd}"
    );

    // Also verify demographic drift through real expose_person calls with older sharers.
    let trend_id = media
        .buy_ad(
            &mut world,
            Purse::Outside,
            gram_id,
            "Retro diner jacket drop".into(),
            Some(diner),
            Values([0.0, 0.1, 0.0, 0.0, 0.0, 0.65]),
            1_500,
        )
        .unwrap();
    let age_before = media.meme(trend_id).unwrap().age_bucket;
    for &id in &alive[2..7] {
        world.who_mut(id).age = 68;
        world.who_mut(id).values = Values([0.0, 0.1, 0.0, 0.0, 0.0, 0.65]);
        world.who_mut(id).bored = 0.8;
        let _ = media.expose_person(&world, id, trend_id, 0.6, 500 + u64::from(id));
    }
    let age_after = media.meme(trend_id).unwrap().age_bucket;
    assert!(
        age_after > age_before,
        "older crowd sharing should raise age_bucket: before={age_before}, after={age_after}"
    );

    // Quote mutation produces deterministic non-identical rumor variants.
    let original_quote = "The cheap diner bought 2 tiny pies and said everything was fine.";
    let mut_a = MediaWorld::mutate_quote(original_quote, 42);
    let mut_b = MediaWorld::mutate_quote(original_quote, 99);
    assert_eq!(mut_a, MediaWorld::mutate_quote(original_quote, 42));
    assert_ne!(mut_a, original_quote);
    assert_ne!(mut_b, original_quote);

    // Reality check exposes hype scandal, spawns backlash anti-meme, flips demand_pull negative.
    let fan = aligned[1];
    assert!(media.demand_pull(fan, diner) > 0.0);
    let day = media.day;
    let anti_id = media
        .reality_check(target_ad_id, -0.8, Some(skeptics[0]), day)
        .expect("bad reality quality must trigger scandal anti-meme");
    assert!(media.meme(target_ad_id).unwrap().exposed_scandal);
    assert!(media.meme(target_ad_id).unwrap().valence < 0.0);
    assert_eq!(media.meme(anti_id).unwrap().mutated_from, Some(target_ad_id));
    let backlash_pull_fan = media.demand_pull(fan, diner);
    assert!(
        backlash_pull_fan < 0.0,
        "scandal must flip fan demand_pull negative, got {backlash_pull_fan}"
    );

    // Expose a fresh bystander only to the backlash anti-meme; boycott pull must be negative.
    let bystander = alive[alive.len() - 1];
    world.who_mut(bystander).bored = 0.8;
    let out_anti = media.expose_person(&world, bystander, anti_id, 0.7, 777);
    assert!(matches!(
        out_anti,
        ExposureOutcome::Adopted | ExposureOutcome::Shared
    ));
    let bystander_pull = media.demand_pull(bystander, diner);
    assert!(
        bystander_pull < 0.0,
        "backlash anti-meme must drive negative pull, got {bystander_pull}"
    );

    // Sparse bound check & per-town meme cap.
    assert!(media.active_memes.len() <= MAX_ACTIVE_MEMES);
    assert_eq!(total_money(&world, &media), money_start);

    println!(
        "MEDIA_METRICS money_delta={money_delta} tills_cents={expected_tills} ads_bought={ads_bought} ads_failed={ads_failed} aligned_adopt_pct={aligned_pct:.1} skeptic_resist_pct={skeptic_pct:.1} fatigue_pull={pull_after_1:.3}->{pull_after_10:.3} cringe={s_young_crowd:.3}->{s_old_crowd:.3} age_bucket={age_before:.3}->{age_after:.3} backlash_fan_pull={backlash_pull_fan:.3} bystander_pull={bystander_pull:.3} memes={} event_posts={}",
        media.active_memes.len(),
        event_posts_len
    );
    println!("HEADLINE: {headline_sample}");
    println!("POST: {sample_post}");
    println!("QUOTE_MUT: {mut_a}");
}

#[test]
fn step_town_media_economy_conserves_money_and_formats_phone_cards() {
    let mut world = World::small(19);
    world.rules.keeps = Some(5);
    let mut media = MediaWorld::for_world(&world, 19);
    let start_money = total_money(&world, &media);

    let mut total_exposures = 0usize;
    let mut total_ads = 0usize;
    for _ in 0..28 {
        world.advance(DAY);
        let rep = media.step_town_media_economy(&mut world, 16);
        total_exposures += rep.exposures;
        total_ads += rep.ads_bought;
    }

    assert_eq!(total_money(&world, &media), start_money, "money must stay conserved");
    assert!(total_exposures > 0, "expected organic exposures");
    if let Some(post) = media.feed.last() {
        let card = media.format_phone_feed_card(post, &world);
        assert!(card.handle.starts_with('@'));
        assert!(!card.caption.is_empty());
        assert_eq!(card.post_id, post.id);
    }
    println!("STEP_MEDIA_OK exposures={total_exposures} ads={total_ads} feed={}", media.feed.len());
}
