// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Exact 5-channel algebraic parity, numerical safety, and 100k-NPC throughput
//! verification for [`DualCultureField`] vs exact per-meme [`TownMedia::react`].

use foreplay_eris::society::{
    ActiveMeme, DUAL_CULTURE_LANES, DualCultureField, MAX_ACTIVE_MEMES, MemeKind, OutletKind,
    PersonaTraits, TownMedia,
};
use std::hint::black_box;
use std::time::Instant;

const RESIDENT_COUNT: u32 = 4_096;
const BENCH_NPCS: usize = 100_000;

#[derive(Clone, Copy, Debug)]
struct DualParityStats {
    max_abs_err: f64,
    pearson_r: f64,
    spearman_rho: f64,
    sign_agree_pct: f64,
    eval_min: f64,
    eval_max: f64,
    react_min: f64,
    react_max: f64,
}

fn pearson_r(xs: &[f64], ys: &[f64]) -> f64 {
    assert_eq!(xs.len(), ys.len());
    if xs.len() < 2 {
        return 0.0;
    }
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let (mut cov, mut vx, mut vy) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in xs.iter().zip(ys) {
        let dx = x - mx;
        let dy = y - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let denom = (vx * vy).sqrt();
    if denom > 1e-15 { cov / denom } else { 0.0 }
}

fn average_ranks(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]).then_with(|| a.cmp(&b)));
    let mut ranks = vec![0.0_f64; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && values[order[j]] == values[order[i]] {
            j += 1;
        }
        let avg_rank = (i + j + 1) as f64 * 0.5;
        for &idx in &order[i..j] {
            ranks[idx] = avg_rank;
        }
        i = j;
    }
    ranks
}

fn spearman_rho(xs: &[f64], ys: &[f64]) -> f64 {
    assert_eq!(xs.len(), ys.len());
    if xs.len() < 2 {
        return 0.0;
    }
    let rx = average_ranks(xs);
    let ry = average_ranks(ys);
    pearson_r(&rx, &ry)
}

fn sign_bucket(v: f64) -> i8 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

fn all_trait_corners(town: u16) -> [PersonaTraits; 16] {
    let zero = PersonaTraits {
        skepticism: 0,
        social: 0,
        status: 0,
        impulsive: 0,
        town,
        salt: 0,
    };
    let mut out = [zero; 16];
    for (idx, slot) in out.iter_mut().enumerate() {
        *slot = PersonaTraits {
            skepticism: if idx & 1 != 0 { 255 } else { 0 },
            social: if idx & 2 != 0 { 255 } else { 0 },
            status: if idx & 4 != 0 { 255 } else { 0 },
            impulsive: if idx & 8 != 0 { 255 } else { 0 },
            town,
            salt: idx as u16,
        };
    }
    out
}

fn resident_and_corner_population(town: u16) -> Vec<PersonaTraits> {
    let mut pop = Vec::with_capacity(RESIDENT_COUNT as usize + 16);
    for id in 0..RESIDENT_COUNT {
        pop.push(PersonaTraits::from_resident(id, town));
    }
    pop.extend_from_slice(&all_trait_corners(town));
    pop
}

fn mean_react_affinity(media: &TownMedia, traits: PersonaTraits) -> f32 {
    let memes = media.active_in(traits.town);
    if memes.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for m in memes {
        let r = media
            .react(traits, m.id)
            .expect("active meme id must resolve in TownMedia::react");
        sum += f64::from(r.affinity);
    }
    (sum / memes.len() as f64) as f32
}

fn evaluate_climate(media: &TownMedia, town: u16, population: &[PersonaTraits]) -> DualParityStats {
    let field = DualCultureField::from_town(media, town);
    assert_eq!(field, DualCultureField::from_memes(media.active_in(town)));
    assert!(field.channels[4] <= 0.0, "neg_backlash channel must be <= 0.0");
    assert!((0.0..=1.0).contains(&field.active_load()));
    assert!((0.0..=1.0).contains(&field.mean_freshness()));
    assert!((0.0..=1.0).contains(&field.interrupt_ratio()));

    let mut eval_scores = Vec::with_capacity(population.len());
    let mut react_scores = Vec::with_capacity(population.len());
    let mut max_abs_err = 0.0_f64;
    let mut agree = 0usize;
    let mut eval_min = f64::INFINITY;
    let mut eval_max = f64::NEG_INFINITY;
    let mut react_min = f64::INFINITY;
    let mut react_max = f64::NEG_INFINITY;

    for &traits in population {
        let profile = DualCultureField::npc_profile(traits);
        let ev = field.eval(&profile);
        let ev_inline = field.eval_traits(traits);
        assert_eq!(
            ev, ev_inline,
            "eval_traits must match eval(&npc_profile(t)) verbatim"
        );
        assert!(
            ev.is_finite() && (-1.0..=1.0).contains(&ev),
            "DualCultureField::eval out of finite [-1, 1]: {ev}"
        );

        let mr = mean_react_affinity(media, traits);
        assert!(
            mr.is_finite() && (-1.0..=1.0).contains(&mr),
            "mean TownMedia::react out of finite [-1, 1]: {mr}"
        );

        let ev64 = f64::from(ev);
        let mr64 = f64::from(mr);
        max_abs_err = max_abs_err.max((ev64 - mr64).abs());
        eval_min = eval_min.min(ev64);
        eval_max = eval_max.max(ev64);
        react_min = react_min.min(mr64);
        react_max = react_max.max(mr64);
        if sign_bucket(ev64) == sign_bucket(mr64) {
            agree += 1;
        }
        eval_scores.push(ev64);
        react_scores.push(mr64);
    }

    DualParityStats {
        max_abs_err,
        pearson_r: pearson_r(&eval_scores, &react_scores),
        spearman_rho: spearman_rho(&eval_scores, &react_scores),
        sign_agree_pct: 100.0 * agree as f64 / population.len() as f64,
        eval_min,
        eval_max,
        react_min,
        react_max,
    }
}

fn build_pos_12(town: u16) -> TownMedia {
    let mut media = TownMedia::new();
    let entries: [(MemeKind, OutletKind, u32, &str); 12] = [
        (MemeKind::News, OutletKind::Tv, u32::MAX, "Harbor festival opens early"),
        (MemeKind::News, OutletKind::Newspaper, 1, "Council approves park benches"),
        (MemeKind::TrafficAlert, OutletKind::Radio, 2, "Bridge lane cleared ahead of rush"),
        (MemeKind::TrafficAlert, OutletKind::Eristagram, 3, "School zone lights active"),
        (MemeKind::SupplyAlert, OutletKind::Radio, 4, "Fresh produce truck arrived"),
        (MemeKind::SupplyAlert, OutletKind::Newspaper, 5, "Depot restocked winter salt"),
        (MemeKind::ProductAd, OutletKind::Ad, u32::MAX, "Sunbeam espresso roast launch"),
        (MemeKind::ProductAd, OutletKind::Tv, u32::MAX, "Civic bike tuneup coupon"),
        (MemeKind::Rumor, OutletKind::Eristagram, 6, "Secret bakery opening Friday"),
        (MemeKind::Rumor, OutletKind::Newspaper, 7, "Dock murals painted overnight"),
        (MemeKind::Cultural, OutletKind::Eristagram, u32::MAX, "Tramway brass jam tonight"),
        (MemeKind::Cultural, OutletKind::Ad, u32::MAX, "Night market lantern walk"),
    ];
    for (kind, outlet, edge, headline) in entries {
        assert!(
            media.broadcast(town, kind, outlet, edge, headline).is_some(),
            "POS_12 broadcast must succeed for {kind:?}/{outlet:?}"
        );
    }
    media
}

fn build_mix_7(town: u16) -> TownMedia {
    let mut media = TownMedia::new();
    let entries: [(MemeKind, OutletKind, u32, &str, u32, f32); 7] = [
        (MemeKind::News, OutletKind::Newspaper, 10, "Library adds Sunday hours", 0, 0.0),
        (MemeKind::TrafficAlert, OutletKind::Radio, 11, "West ring detour active", 0, 0.0),
        (MemeKind::SupplyAlert, OutletKind::Tv, 12, "Grain shipment slightly late", 0, 0.30),
        (MemeKind::ProductAd, OutletKind::Ad, u32::MAX, "Morning tea bundle", 0, 0.0),
        (MemeKind::ProductAd, OutletKind::Tv, u32::MAX, "Overplayed sofa jingle", 12, 0.0),
        (MemeKind::Rumor, OutletKind::Eristagram, 13, "Rumor: station roof leaking", 0, 0.85),
        (MemeKind::Cultural, OutletKind::Eristagram, u32::MAX, "Street choir flash set", 0, 0.0),
    ];
    for (kind, outlet, edge, headline, repeats, contradiction) in entries {
        let id = media
            .broadcast(town, kind, outlet, edge, headline)
            .expect("MIX_7 broadcast must succeed");
        if repeats > 0 {
            assert!(media.repeat_broadcast(id, repeats));
        }
        if contradiction > 0.0 {
            assert!(media.apply_reality_check(id, contradiction));
        }
    }
    media
}

fn build_neg_6(town: u16) -> TownMedia {
    let mut media = TownMedia::new();
    let entries: [(MemeKind, OutletKind, u32, &str); 6] = [
        (MemeKind::News, OutletKind::Tv, 20, "Overblown harbor scare"),
        (MemeKind::TrafficAlert, OutletKind::Radio, 21, "Phantom closure broadcast"),
        (MemeKind::SupplyAlert, OutletKind::Newspaper, 22, "Hoax shortage notice"),
        (MemeKind::ProductAd, OutletKind::Ad, u32::MAX, "Miracle soda spam"),
        (MemeKind::Rumor, OutletKind::Eristagram, 23, "Fabricated market scandal"),
        (MemeKind::Cultural, OutletKind::Eristagram, u32::MAX, "Cringe viral dance ad"),
    ];
    for (kind, outlet, edge, headline) in entries {
        let id = media
            .broadcast(town, kind, outlet, edge, headline)
            .expect("NEG_6 broadcast must succeed");
        assert!(media.repeat_broadcast(id, 12));
        assert!(media.apply_reality_check(id, 0.95));
    }
    media
}

#[test]
fn dual_culture_exact_parity_all_climates() {
    let town = 0u16;
    let population = resident_and_corner_population(town);
    let corners = all_trait_corners(town);

    // 1. POS_12 (12 memes across all 6 kinds & 5 outlets).
    let pos_12 = build_pos_12(town);
    assert_eq!(pos_12.active_in(town).len(), 12);
    let pos_field = DualCultureField::from_town(&pos_12, town);
    assert!((pos_field.active_load() - 12.0 / MAX_ACTIVE_MEMES as f32).abs() < 1e-6);
    assert!((pos_field.mean_freshness() - 1.0).abs() < 1e-6);
    assert!((pos_field.interrupt_ratio() - 0.5).abs() < 1e-6);

    // 2. MIX_7 (positive + fatigued + contradicted).
    let mix_7 = build_mix_7(town);
    assert_eq!(mix_7.active_in(town).len(), 7);
    let mix_field = DualCultureField::from_town(&mix_7, town);
    assert!(mix_field.channels[4] < 0.0, "MIX_7 must populate neg_backlash");

    // 3. NEG_6 (all negative backlash).
    let neg_6 = build_neg_6(town);
    assert_eq!(neg_6.active_in(town).len(), 6);
    for m in neg_6.active_in(town) {
        assert!(m.sentiment < 0.0);
    }

    // 4. NEG_3_INTR@18h (decayed 18h negative interrupts — old CultureField was r=0.0809).
    let mut neg_3_18h = neg_6.clone();
    for _ in 0..18 {
        neg_3_18h.decay_hour();
    }
    assert_eq!(neg_3_18h.active_in(town).len(), 3);
    let neg3_field = DualCultureField::from_town(&neg_3_18h, town);
    assert!((neg3_field.interrupt_ratio() - 1.0).abs() < 1e-6);
    assert!((neg3_field.mean_freshness() - 0.28).abs() < 1e-4);

    let climates: [(&str, &TownMedia); 4] = [
        ("POS_12", &pos_12),
        ("MIX_7", &mix_7),
        ("NEG_6", &neg_6),
        ("NEG_3_INTR@18h", &neg_3_18h),
    ];

    for (name, media) in climates {
        let stats = evaluate_climate(media, town, &population);
        println!(
            "DUAL_PARITY {name:14} (active={:2}, n={}): max_abs_err={:.3e} \
             pearson_r={:.6} spearman_rho={:.6} sign_agree={:.2}% \
             eval=[{:.4}, {:.4}] react=[{:.4}, {:.4}]",
            media.active_in(town).len(),
            population.len(),
            stats.max_abs_err,
            stats.pearson_r,
            stats.spearman_rho,
            stats.sign_agree_pct,
            stats.eval_min,
            stats.eval_max,
            stats.react_min,
            stats.react_max,
        );
        assert!(
            stats.max_abs_err < 1e-5,
            "{name}: max_abs_err {:.3e} >= 1e-5",
            stats.max_abs_err
        );
        assert!(
            stats.pearson_r > 0.9999,
            "{name}: pearson_r {:.6} <= 0.9999",
            stats.pearson_r
        );
        assert!(
            stats.spearman_rho > 0.9999,
            "{name}: spearman_rho {:.6} <= 0.9999",
            stats.spearman_rho
        );
        assert_eq!(
            stats.sign_agree_pct, 100.0,
            "{name}: sign_agree {:.2}% != 100.0%",
            stats.sign_agree_pct
        );
    }

    // 5. Empty town -> exact 0.0 across all 16 corners & informational lanes.
    let empty = TownMedia::new();
    let empty_field = DualCultureField::from_town(&empty, town);
    assert_eq!(empty_field.channels, [0.0; DUAL_CULTURE_LANES]);
    assert_eq!(empty_field.active_load(), 0.0);
    assert_eq!(empty_field.mean_freshness(), 0.0);
    assert_eq!(empty_field.interrupt_ratio(), 0.0);
    for &traits in &corners {
        assert_eq!(empty_field.eval_traits(traits), 0.0);
        assert_eq!(mean_react_affinity(&empty, traits), 0.0);
    }

    // 6. Single ProductAd: fresh (max-skeptic exact 0.0!), fatigued, debunked.
    let mut fresh_ad = TownMedia::new();
    let ad_id = fresh_ad
        .broadcast(town, MemeKind::ProductAd, OutletKind::Ad, u32::MAX, "Glossy sneakers")
        .expect("fresh ProductAd broadcast must succeed");
    let fresh_field = DualCultureField::from_town(&fresh_ad, town);

    let max_skeptic = PersonaTraits {
        skepticism: 255,
        social: 0,
        status: 0,
        impulsive: 0,
        town,
        salt: 0,
    };
    assert_eq!(
        fresh_field.eval_traits(max_skeptic),
        0.0,
        "max-skeptic must get exact 0.0 on fresh ProductAd"
    );
    assert_eq!(mean_react_affinity(&fresh_ad, max_skeptic), 0.0);

    let mut fatigued_ad = fresh_ad.clone();
    assert!(fatigued_ad.repeat_broadcast(ad_id, 12));
    assert!(fatigued_ad.active_in(town)[0].sentiment < 0.0);
    let fatigued_field = DualCultureField::from_town(&fatigued_ad, town);

    let mut debunked_ad = fresh_ad.clone();
    assert!(debunked_ad.apply_reality_check(ad_id, 0.95));
    assert!(debunked_ad.active_in(town)[0].sentiment < 0.0);
    let debunked_field = DualCultureField::from_town(&debunked_ad, town);

    let mut zero_corners = 0usize;
    for &traits in &corners {
        let ev_fresh = fresh_field.eval_traits(traits);
        let mr_fresh = mean_react_affinity(&fresh_ad, traits);
        let ev_fat = fatigued_field.eval_traits(traits);
        let mr_fat = mean_react_affinity(&fatigued_ad, traits);
        let ev_deb = debunked_field.eval_traits(traits);
        let mr_deb = mean_react_affinity(&debunked_ad, traits);

        assert!((f64::from(ev_fresh) - f64::from(mr_fresh)).abs() < 1e-6);
        assert!((f64::from(ev_fat) - f64::from(mr_fat)).abs() < 1e-6);
        assert!((f64::from(ev_deb) - f64::from(mr_deb)).abs() < 1e-6);
        assert_eq!(sign_bucket(f64::from(ev_fresh)), sign_bucket(f64::from(mr_fresh)));
        assert_eq!(sign_bucket(f64::from(ev_fat)), sign_bucket(f64::from(mr_fat)));
        assert_eq!(sign_bucket(f64::from(ev_deb)), sign_bucket(f64::from(mr_deb)));
        assert!(ev_fat < 0.0 && ev_deb < 0.0 && ev_deb <= ev_fat);
        assert!(ev_fresh >= 0.0 && ev_fresh > ev_fat && ev_fresh > ev_deb);
        if ev_fresh == 0.0 {
            zero_corners += 1;
        }
    }
    assert_eq!(zero_corners, 8, "exact 8/16 skeptic-dominated corners must yield 0.0");

    // Non-zero town ID isolation check via from_town.
    let town7_media = build_pos_12(7);
    let town7_pop = resident_and_corner_population(7);
    let town7_stats = evaluate_climate(&town7_media, 7, &town7_pop);
    assert!(town7_stats.max_abs_err < 1e-5);
    assert_eq!(town7_stats.sign_agree_pct, 100.0);
}

#[test]
fn dual_culture_nan_inf_1e38_safety() {
    assert_eq!(DUAL_CULTURE_LANES, 8);
    assert_eq!(std::mem::size_of::<DualCultureField>(), 32);
    assert_eq!(std::mem::align_of::<DualCultureField>(), 4);

    // 1. Non-finite and extreme-magnitude ActiveMeme fields must never poison projection.
    let mk = |id: u32, kind: MemeKind, sentiment: f32, freshness: f32| ActiveMeme {
        id,
        town: 0,
        kind,
        outlet: OutletKind::Radio,
        edge: id,
        freshness,
        exposures: 1,
        fatigue: 0.0,
        backlash: 0.0,
        sentiment,
        contradiction: 0.0,
        headline: format!("synthetic {id}"),
        mutated_from: None,
    };
    let toxic_memes = [
        mk(1, MemeKind::News, f32::NAN, f32::NAN),
        mk(2, MemeKind::TrafficAlert, f32::INFINITY, f32::INFINITY),
        mk(3, MemeKind::SupplyAlert, f32::NEG_INFINITY, f32::NEG_INFINITY),
        mk(4, MemeKind::ProductAd, 1e38, 1e38),
        mk(5, MemeKind::Rumor, -1e38, -1e38),
        mk(6, MemeKind::Cultural, f32::MAX, 0.5),
        mk(7, MemeKind::Cultural, f32::MIN, -0.5),
    ];
    let toxic_field = DualCultureField::from_memes(&toxic_memes);
    for (lane, &v) in toxic_field.channels.iter().enumerate() {
        assert!(v.is_finite(), "channel[{lane}] non-finite: {v}");
    }
    assert!(toxic_field.channels[4] <= 0.0);
    assert!((0.0..=1.0).contains(&toxic_field.active_load()));
    assert!((0.0..=1.0).contains(&toxic_field.mean_freshness()));
    assert!((0.0..=1.0).contains(&toxic_field.interrupt_ratio()));
    for &traits in &all_trait_corners(0) {
        let score = toxic_field.eval_traits(traits);
        assert!(
            score.is_finite() && (-1.0..=1.0).contains(&score),
            "toxic meme projection out of finite [-1, 1]: {score}"
        );
    }

    // 2. Oversized slice clamps active_load cleanly to 1.0.
    let oversized: Vec<ActiveMeme> = (0..(MAX_ACTIVE_MEMES + 8) as u32)
        .map(|id| mk(id, MemeKind::News, 0.5, 0.75))
        .collect();
    let over_field = DualCultureField::from_memes(&oversized);
    assert_eq!(over_field.active_load(), 1.0);
    assert!((over_field.mean_freshness() - 0.75).abs() < 1e-6);
    assert_eq!(over_field.interrupt_ratio(), 1.0);

    // 3. Direct poisoned DualCultureField + poisoned profiles (NaN, ±inf, 1e38, f32::MAX).
    let poisoned = DualCultureField {
        channels: [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1e38,
            -1e38,
            f32::NAN,
            f32::INFINITY,
            -5.0,
        ],
    };
    assert_eq!(poisoned.active_load(), 0.0);
    assert_eq!(poisoned.mean_freshness(), 0.0);
    assert_eq!(poisoned.interrupt_ratio(), 0.0);

    let bad_profiles: [[f32; 5]; 6] = [
        [1.0; 5],
        [f32::NAN; 5],
        [f32::INFINITY; 5],
        [f32::NEG_INFINITY; 5],
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e38, 1e38],
        [f32::MAX; 5],
    ];
    for profile in &bad_profiles {
        let v = poisoned.eval(profile);
        assert!(
            v.is_finite() && (-1.0..=1.0).contains(&v),
            "poisoned eval out of finite [-1, 1] for {profile:?}: {v}"
        );
    }

    // f64 accumulation prevents 1e38 * 1e38 f32 overflow into inf/NaN.
    let huge_pos = DualCultureField {
        channels: [1e38, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    };
    assert_eq!(huge_pos.eval(&[1e38, 0.0, 0.0, 0.0, 0.0]), 1.0);
    let huge_neg = DualCultureField {
        channels: [0.0, 0.0, 0.0, 0.0, -1e38, 0.0, 0.0, 0.0],
    };
    assert_eq!(huge_neg.eval(&[0.0, 0.0, 0.0, 0.0, 1e38]), -1.0);
    let max_all = DualCultureField {
        channels: [f32::MAX; DUAL_CULTURE_LANES],
    };
    assert_eq!(max_all.eval(&[f32::MAX; 5]), 1.0);
    assert_eq!(max_all.active_load(), 1.0);
    assert_eq!(max_all.mean_freshness(), 1.0);
    assert_eq!(max_all.interrupt_ratio(), 1.0);

    // 4. Negative untrusted profile weights must clamp to 0.0 and NEVER flip sign.
    let backlash_only = DualCultureField {
        channels: [0.0, 0.0, 0.0, 0.0, -0.85, 0.25, 0.5, 0.5],
    };
    let neg_weights = [-1.0_f32, -2.0, -3.0, -4.0, -5.0];
    let v_backlash = backlash_only.eval(&neg_weights);
    assert!(
        v_backlash.is_finite() && v_backlash <= 0.0 && v_backlash == 0.0,
        "negative untrusted weights flipped backlash positive: {v_backlash}"
    );
    assert_eq!(backlash_only.eval(&[0.0, 0.0, 0.0, 0.0, -1e38]), 0.0);

    let pos_only = DualCultureField {
        channels: [0.85, 0.5, 0.4, 0.3, 0.0, 0.25, 0.5, 1.0],
    };
    let v_pos = pos_only.eval(&neg_weights);
    assert!(
        v_pos.is_finite() && v_pos >= 0.0 && v_pos == 0.0,
        "negative untrusted weights flipped positive field negative: {v_pos}"
    );
}

#[test]
fn bench_dual_culture_100k_vs_react() {
    let town = 0u16;
    let mut media = TownMedia::new();
    let outlets = [
        OutletKind::Radio,
        OutletKind::Tv,
        OutletKind::Ad,
        OutletKind::Eristagram,
        OutletKind::Newspaper,
    ];
    for i in 0..MAX_ACTIVE_MEMES {
        let kind = match i % 6 {
            0 => MemeKind::News,
            1 => MemeKind::TrafficAlert,
            2 => MemeKind::SupplyAlert,
            3 => MemeKind::ProductAd,
            4 => MemeKind::Rumor,
            _ => MemeKind::Cultural,
        };
        let outlet = outlets[i % outlets.len()];
        let id = media
            .broadcast(town, kind, outlet, i as u32, format!("bench meme {i}"))
            .expect("32-meme town must accept unique headlines");
        if i % 4 == 0 {
            assert!(media.repeat_broadcast(id, 12));
            assert!(media.apply_reality_check(id, 0.85));
        } else if i % 7 == 0 {
            assert!(media.apply_reality_check(id, 0.35));
        }
    }
    assert_eq!(media.active_in(town).len(), MAX_ACTIVE_MEMES);

    let field = black_box(DualCultureField::from_town(&media, town));
    let active_ids: Vec<u32> = media.active_in(town).iter().map(|m| m.id).collect();
    let residents: Vec<PersonaTraits> = (0..BENCH_NPCS as u32)
        .map(|id| PersonaTraits::from_resident(id, town))
        .collect();
    let profiles: Vec<[f32; 5]> = residents
        .iter()
        .copied()
        .map(DualCultureField::npc_profile)
        .collect();

    // Baseline: exact mean TownMedia::react across all 32 active memes.
    let inv_memes = 1.0_f64 / active_ids.len() as f64;
    let t_react = Instant::now();
    let mut react_sink = 0.0_f64;
    for &traits in &residents {
        let mut sum = 0.0_f64;
        for &id in &active_ids {
            sum += f64::from(
                media
                    .react(traits, id)
                    .expect("active meme id must resolve in TownMedia::react")
                    .affinity,
            );
        }
        react_sink += black_box(sum * inv_memes);
    }
    let react_ns = t_react.elapsed().as_secs_f64() * 1e9 / BENCH_NPCS as f64;
    black_box(react_sink);

    // Warm up + best-of-5 measurement to eliminate OS scheduler preemption noise.
    let mut eval_ns = f64::INFINITY;
    let mut eval_sink = 0.0_f64;
    for _ in 0..5 {
        let t_eval = Instant::now();
        let mut sink = 0.0_f64;
        for p in &profiles {
            sink += f64::from(black_box(field.eval(p)));
        }
        let ns = t_eval.elapsed().as_secs_f64() * 1e9 / BENCH_NPCS as f64;
        eval_ns = eval_ns.min(ns);
        eval_sink = sink;
    }
    black_box(eval_sink);

    let mut traits_ns = f64::INFINITY;
    let mut traits_sink = 0.0_f64;
    for _ in 0..5 {
        let t_traits = Instant::now();
        let mut sink = 0.0_f64;
        for &traits in &residents {
            sink += f64::from(black_box(field.eval_traits(traits)));
        }
        let ns = t_traits.elapsed().as_secs_f64() * 1e9 / BENCH_NPCS as f64;
        traits_ns = traits_ns.min(ns);
        traits_sink = sink;
    }
    black_box(traits_sink);

    let mean_diff = (eval_sink - react_sink).abs() / BENCH_NPCS as f64;
    assert!(
        mean_diff < 1e-5,
        "100k bench parity drift: mean_diff={mean_diff:.3e}"
    );
    let traits_diff = (traits_sink - eval_sink).abs() / BENCH_NPCS as f64;
    assert!(
        traits_diff < 1e-6,
        "eval_traits vs eval drift: {traits_diff:.3e}"
    );

    let speedup = react_ns / eval_ns.max(1e-6);
    let traits_speedup = react_ns / traits_ns.max(1e-6);
    println!(
        "BENCH DualCultureField (100k NPCs, 32 active memes): \
         react={react_ns:.2}ns/npc | \
         eval={eval_ns:.2}ns/npc ({speedup:.1}x) | \
         eval_traits={traits_ns:.2}ns/npc ({traits_speedup:.1}x) | \
         mean_diff={mean_diff:.2e}"
    );

    if cfg!(not(debug_assertions)) {
        assert!(
            speedup >= 25.0,
            "DualCultureField::eval speedup {speedup:.1}x < 25.0x (eval={eval_ns:.2}ns, react={react_ns:.2}ns)"
        );
        assert!(
            eval_ns < 5.0,
            "DualCultureField::eval {eval_ns:.2}ns/npc >= 5.0ns/npc"
        );
    }
}
