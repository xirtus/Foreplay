// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Honest parity verification between [`CultureField::eval`] (32-byte town summary)
//! and exact per-meme [`TownMedia::react`] across all 6 [`MemeKind`]s, all 5
//! [`OutletKind`]s, fatigue/backlash sweeps, hourly decay, and trait corners.

use foreplay_eris::society::{
    CultureField, MemeKind, OutletKind, PersonaTraits, TownMedia,
};
use std::hint::black_box;
use std::time::Instant;

const RESIDENT_COUNT: u32 = 4_096;

#[derive(Clone, Copy, Debug)]
struct ParityStats {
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
        // 1-based tie-averaged rank across [i, j).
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

fn all_trait_corners() -> [PersonaTraits; 16] {
    let zero = PersonaTraits {
        skepticism: 0,
        social: 0,
        status: 0,
        impulsive: 0,
        town: 0,
        salt: 0,
    };
    let mut out = [zero; 16];
    for (idx, slot) in out.iter_mut().enumerate() {
        *slot = PersonaTraits {
            skepticism: if idx & 1 != 0 { 255 } else { 0 },
            social: if idx & 2 != 0 { 255 } else { 0 },
            status: if idx & 4 != 0 { 255 } else { 0 },
            impulsive: if idx & 8 != 0 { 255 } else { 0 },
            town: 0,
            salt: idx as u16,
        };
    }
    out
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

fn evaluate_population(media: &TownMedia, residents: &[PersonaTraits]) -> (Vec<f64>, Vec<f64>, ParityStats) {
    let field = CultureField::from_memes(media.active_in(0));
    let mut eval_scores = Vec::with_capacity(residents.len());
    let mut react_scores = Vec::with_capacity(residents.len());
    let mut agree = 0usize;
    let mut eval_min = f64::INFINITY;
    let mut eval_max = f64::NEG_INFINITY;
    let mut react_min = f64::INFINITY;
    let mut react_max = f64::NEG_INFINITY;

    for &traits in residents {
        let w = CultureField::npc_weights(traits);
        let ev = field.eval(&w);
        assert!(
            ev.is_finite() && (-1.0..=1.0).contains(&ev),
            "CultureField::eval out of finite [-1, 1]: {ev}"
        );
        let mr = mean_react_affinity(media, traits);
        assert!(
            mr.is_finite() && (-1.0..=1.0).contains(&mr),
            "mean TownMedia::react out of finite [-1, 1]: {mr}"
        );
        let ev64 = f64::from(ev);
        let mr64 = f64::from(mr);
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

    let stats = ParityStats {
        pearson_r: pearson_r(&eval_scores, &react_scores),
        spearman_rho: spearman_rho(&eval_scores, &react_scores),
        sign_agree_pct: 100.0 * agree as f64 / residents.len() as f64,
        eval_min,
        eval_max,
        react_min,
        react_max,
    };
    (eval_scores, react_scores, stats)
}

fn build_positive_town_media() -> TownMedia {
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
            media.broadcast(0, kind, outlet, edge, headline).is_some(),
            "broadcast must succeed for {kind:?}/{outlet:?}"
        );
    }
    media
}

fn build_mixed_town_media() -> TownMedia {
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
            .broadcast(0, kind, outlet, edge, headline)
            .expect("broadcast must succeed in mixed climate");
        if repeats > 0 {
            assert!(media.repeat_broadcast(id, repeats));
        }
        if contradiction > 0.0 {
            assert!(media.apply_reality_check(id, contradiction));
        }
    }
    media
}

fn build_negative_town_media() -> (TownMedia, Vec<u32>) {
    let mut media = TownMedia::new();
    let entries: [(MemeKind, OutletKind, u32, &str); 6] = [
        (MemeKind::News, OutletKind::Tv, 20, "Overblown harbor scare"),
        (MemeKind::TrafficAlert, OutletKind::Radio, 21, "Phantom closure broadcast"),
        (MemeKind::SupplyAlert, OutletKind::Newspaper, 22, "Hoax shortage notice"),
        (MemeKind::ProductAd, OutletKind::Ad, u32::MAX, "Miracle soda spam"),
        (MemeKind::Rumor, OutletKind::Eristagram, 23, "Fabricated market scandal"),
        (MemeKind::Cultural, OutletKind::Eristagram, u32::MAX, "Cringe viral dance ad"),
    ];
    let mut ids = Vec::with_capacity(entries.len());
    for (kind, outlet, edge, headline) in entries {
        let id = media
            .broadcast(0, kind, outlet, edge, headline)
            .expect("broadcast must succeed in negative climate");
        assert!(media.repeat_broadcast(id, 12));
        assert!(media.apply_reality_check(id, 0.95));
        ids.push(id);
    }
    (media, ids)
}

#[test]
fn culture_field_vs_town_media_react_positive_climate() {
    let residents: Vec<PersonaTraits> = (0..RESIDENT_COUNT)
        .map(|id| PersonaTraits::from_resident(id, 0))
        .collect();
    let weights: Vec<[f32; 8]> = residents
        .iter()
        .copied()
        .map(CultureField::npc_weights)
        .collect();

    // Pure-positive climate covering all 6 MemeKinds and all 5 OutletKinds.
    let pos_media = build_positive_town_media();
    assert_eq!(pos_media.active_in(0).len(), 12);
    let (_pos_eval, _pos_react, pos_stats) = evaluate_population(&pos_media, &residents);

    // Measure exact mean TownMedia::react ns/npc vs CultureField::eval ns/npc.
    let pos_field = CultureField::from_memes(pos_media.active_in(0));
    let active_ids: Vec<u32> = pos_media.active_in(0).iter().map(|m| m.id).collect();
    let inv_memes = 1.0_f32 / active_ids.len() as f32;

    let t_react = Instant::now();
    let mut react_sink = 0.0_f32;
    for &traits in &residents {
        let mut sum = 0.0_f32;
        for &id in &active_ids {
            sum += pos_media
                .react(traits, id)
                .expect("active positive-climate meme id must resolve in TownMedia::react")
                .affinity;
        }
        react_sink += black_box(sum * inv_memes);
    }
    let react_ns = t_react.elapsed().as_secs_f64() * 1e9 / RESIDENT_COUNT as f64;
    black_box(react_sink);

    let t_eval = Instant::now();
    let mut eval_sink = 0.0_f32;
    for w in &weights {
        eval_sink += black_box(pos_field.eval(w));
    }
    let eval_ns = t_eval.elapsed().as_secs_f64() * 1e9 / RESIDENT_COUNT as f64;
    black_box(eval_sink);

    let t_eval_full = Instant::now();
    let mut eval_full_sink = 0.0_f32;
    for &traits in &residents {
        let w = CultureField::npc_weights(traits);
        eval_full_sink += black_box(pos_field.eval(&w));
    }
    let eval_full_ns = t_eval_full.elapsed().as_secs_f64() * 1e9 / RESIDENT_COUNT as f64;
    black_box(eval_full_sink);

    let speedup = react_ns / eval_ns.max(1e-6);
    let speedup_with_weights = react_ns / eval_full_ns.max(1e-6);

    println!(
        "PARITY positive (12 memes, 6 kinds, 5 outlets, n={RESIDENT_COUNT}): \
         pearson_r={:.4} spearman_rho={:.4} sign_agree={:.2}% \
         eval=[{:.4}, {:.4}] react=[{:.4}, {:.4}] | \
         react={react_ns:.2}ns/npc eval={eval_ns:.2}ns/npc ({speedup:.1}x) \
         eval+weights={eval_full_ns:.2}ns/npc ({speedup_with_weights:.1}x)",
        pos_stats.pearson_r,
        pos_stats.spearman_rho,
        pos_stats.sign_agree_pct,
        pos_stats.eval_min,
        pos_stats.eval_max,
        pos_stats.react_min,
        pos_stats.react_max,
    );

    assert!(
        pos_stats.sign_agree_pct >= 95.0,
        "pure-positive sign agreement fell below 95%: {:.2}%",
        pos_stats.sign_agree_pct
    );
    assert!(
        pos_stats.pearson_r > 0.50,
        "pure-positive pearson_r fell below 0.50: {:.4}",
        pos_stats.pearson_r
    );
    assert!(
        pos_stats.spearman_rho > 0.50,
        "pure-positive spearman_rho fell below 0.50: {:.4}",
        pos_stats.spearman_rho
    );

    // Realistic mixed climate (fresh news/alerts + fatigued ad + contradicted rumor).
    let mixed_media = build_mixed_town_media();
    let (_mix_eval, _mix_react, mix_stats) = evaluate_population(&mixed_media, &residents);
    println!(
        "PARITY mixed (7 memes, fatigue+contradiction, n={RESIDENT_COUNT}): \
         pearson_r={:.4} spearman_rho={:.4} sign_agree={:.2}% \
         eval=[{:.4}, {:.4}] react=[{:.4}, {:.4}]",
        mix_stats.pearson_r,
        mix_stats.spearman_rho,
        mix_stats.sign_agree_pct,
        mix_stats.eval_min,
        mix_stats.eval_max,
        mix_stats.react_min,
        mix_stats.react_max,
    );
    assert!(
        mix_stats.sign_agree_pct >= 95.0,
        "mixed-climate sign agreement fell below 95%: {:.2}%",
        mix_stats.sign_agree_pct
    );
    assert!(
        mix_stats.pearson_r > 0.50,
        "mixed-climate pearson_r fell below 0.50: {:.4}",
        mix_stats.pearson_r
    );
    assert!(
        mix_stats.spearman_rho > 0.50,
        "mixed-climate spearman_rho fell below 0.50: {:.4}",
        mix_stats.spearman_rho
    );
}

#[test]
fn culture_field_vs_town_media_react_backlash_and_fatigue() {
    let corners = all_trait_corners();
    let residents: Vec<PersonaTraits> = (0..RESIDENT_COUNT)
        .map(|id| PersonaTraits::from_resident(id, 0))
        .collect();

    // Full 6-kind negative climate: 12x repeat_broadcast + 0.95 reality check, swept over 0h/6h/18h.
    let (mut media, _ids) = build_negative_town_media();
    for m in media.active_in(0) {
        assert!(
            m.sentiment < 0.0,
            "expected strictly negative sentiment for {:?}, got {}",
            m.kind,
            m.sentiment
        );
    }

    let mut elapsed_h = 0u32;
    for target_h in [0u32, 6, 18] {
        while elapsed_h < target_h {
            media.decay_hour();
            elapsed_h += 1;
        }
        let active = media.active_in(0);
        let expected_len = if target_h < 18 { 6 } else { 3 };
        assert_eq!(
            active.len(),
            expected_len,
            "unexpected active count at {target_h}h (non-interrupts prune before 18h, interrupts persist)"
        );
        let field = CultureField::from_memes(active);

        // 100% non-positive sign agreement across all 16 {0, 255}^4 PersonaTraits corners.
        let mut corner_non_pos = 0usize;
        for &traits in &corners {
            let ev = field.eval(&CultureField::npc_weights(traits));
            let mr = mean_react_affinity(&media, traits);
            assert!(ev.is_finite() && (-1.0..=1.0).contains(&ev));
            assert!(mr.is_finite() && (-1.0..=1.0).contains(&mr));
            assert!(
                ev <= 0.0 && mr <= 0.0,
                "negative climate flipped positive at {target_h}h for {traits:?}: eval={ev} react={mr}"
            );
            corner_non_pos += 1;
        }
        assert_eq!(corner_non_pos, 16);

        // Honest population correlation report (note: negative-sentiment slope on skepticism
        // differs structurally between TownMedia::react and CultureField::npc_weights).
        let (_ev_v, _mr_v, pop_stats) = evaluate_population(&media, &residents);
        println!(
            "PARITY negative@{target_h:02}h (active={}): \
             corners_non_pos=16/16 sign_agree={:.2}% \
             pearson_r={:.4} spearman_rho={:.4} \
             eval=[{:.4}, {:.4}] react=[{:.4}, {:.4}]",
            active.len(),
            pop_stats.sign_agree_pct,
            pop_stats.pearson_r,
            pop_stats.spearman_rho,
            pop_stats.eval_min,
            pop_stats.eval_max,
            pop_stats.react_min,
            pop_stats.react_max,
        );
        assert!(
            pop_stats.sign_agree_pct >= 95.0,
            "negative climate@{target_h}h sign agreement below 95%: {:.2}%",
            pop_stats.sign_agree_pct
        );
    }

    // Single fatigued (12x) + debunked (0.95) ProductAd across 0h, 6h, 18h decay sweep.
    let mut ad_media = TownMedia::new();
    let ad_id = ad_media
        .broadcast(0, MemeKind::ProductAd, OutletKind::Ad, u32::MAX, "Miracle cola")
        .expect("broadcast must succeed for fatigued/debunked ProductAd sweep");
    assert!(ad_media.repeat_broadcast(ad_id, 12));
    assert!(ad_media.apply_reality_check(ad_id, 0.95));
    let mut ad_h = 0u32;
    for target_h in [0u32, 6, 18] {
        while ad_h < target_h {
            ad_media.decay_hour();
            ad_h += 1;
        }
        let field = CultureField::from_memes(ad_media.active_in(0));
        if target_h < 18 {
            assert_eq!(ad_media.active_in(0).len(), 1);
            for &traits in &corners {
                let ev = field.eval(&CultureField::npc_weights(traits));
                let mr = mean_react_affinity(&ad_media, traits);
                assert!(ev <= 0.0 && mr <= 0.0, "ad@{target_h}h flipped positive: ev={ev} mr={mr}");
            }
        } else {
            assert!(ad_media.active_in(0).is_empty(), "fatigued ProductAd must expire by 18h");
            for &traits in &corners {
                let ev = field.eval(&CultureField::npc_weights(traits));
                assert_eq!(ev, 0.0);
                assert_eq!(mean_react_affinity(&ad_media, traits), 0.0);
            }
        }
    }
}

#[test]
fn culture_field_vs_town_media_react_corner_matrix() {
    let corners = all_trait_corners();

    // 1. Empty town -> exact 0.0 across all 16 corners.
    let empty = TownMedia::new();
    let empty_field = CultureField::from_memes(empty.active_in(0));
    for &traits in &corners {
        let ev = empty_field.eval(&CultureField::npc_weights(traits));
        assert_eq!(ev, 0.0, "empty town must yield 0.0 for {traits:?}");
        assert_eq!(mean_react_affinity(&empty, traits), 0.0);
    }

    // 2. Single breaking TrafficAlert -> strictly finite, in (0.0, 1.0], matching positive sign.
    let mut alert_media = TownMedia::new();
    assert!(
        alert_media
            .broadcast(0, MemeKind::TrafficAlert, OutletKind::Radio, 7, "Bridge closed")
            .is_some()
    );
    let alert_field = CultureField::from_memes(alert_media.active_in(0));
    for &traits in &corners {
        let ev = alert_field.eval(&CultureField::npc_weights(traits));
        let mr = mean_react_affinity(&alert_media, traits);
        assert!(ev.is_finite() && (0.0..=1.0).contains(&ev));
        assert!(ev > 0.0 && mr > 0.0, "fresh TrafficAlert must attract {traits:?}: ev={ev} mr={mr}");
    }

    // 3. Single ProductAd: fresh vs fatigued (12x) vs debunked (0.95).
    let mut fresh_ad = TownMedia::new();
    let fresh_id = fresh_ad
        .broadcast(0, MemeKind::ProductAd, OutletKind::Ad, u32::MAX, "Glossy sneakers")
        .expect("broadcast must succeed for corner-matrix ProductAd");
    let fresh_field = CultureField::from_memes(fresh_ad.active_in(0));

    let mut fatigued_ad = fresh_ad.clone();
    assert!(fatigued_ad.repeat_broadcast(fresh_id, 12));
    assert!(fatigued_ad.active_in(0)[0].sentiment < 0.0);
    let fatigued_field = CultureField::from_memes(fatigued_ad.active_in(0));

    let mut debunked_ad = fresh_ad.clone();
    assert!(debunked_ad.apply_reality_check(fresh_id, 0.95));
    assert!(debunked_ad.active_in(0)[0].sentiment < 0.0);
    let debunked_field = CultureField::from_memes(debunked_ad.active_in(0));

    let mut fresh_pos_corners = 0usize;
    let mut fresh_zero_react_corners = 0usize;
    for &traits in &corners {
        let w = CultureField::npc_weights(traits);
        let ev_fresh = fresh_field.eval(&w);
        let ev_fat = fatigued_field.eval(&w);
        let ev_deb = debunked_field.eval(&w);
        let mr_fresh = mean_react_affinity(&fresh_ad, traits);
        let mr_fat = mean_react_affinity(&fatigued_ad, traits);
        let mr_deb = mean_react_affinity(&debunked_ad, traits);

        for v in [ev_fresh, ev_fat, ev_deb, mr_fresh, mr_fat, mr_deb] {
            assert!(
                v.is_finite() && (-1.0..=1.0).contains(&v),
                "score out of finite [-1, 1] for {traits:?}: {v}"
            );
        }
        assert!(ev_fresh > ev_fat, "fatigued ad must score below fresh ad for {traits:?}");
        assert!(ev_fresh > ev_deb, "debunked ad must score below fresh ad for {traits:?}");
        assert!(ev_fat <= 0.0 && mr_fat <= 0.0, "fatigued ad must be non-positive for {traits:?}");
        assert!(ev_deb <= 0.0 && mr_deb <= 0.0, "debunked ad must be non-positive for {traits:?}");
        assert!(ev_deb <= ev_fat, "0.95-debunked ad (-0.3425) must be <= 12x-fatigued (-0.25) for {traits:?}");
        if ev_fresh > 0.0 {
            fresh_pos_corners += 1;
        }
        if mr_fresh == 0.0 {
            fresh_zero_react_corners += 1;
        }
    }
    println!(
        "PARITY corner_matrix (16 corners): empty=0.0 alert=16/16+ \
         fresh_ad_eval_pos={fresh_pos_corners}/16 fresh_ad_react_zero={fresh_zero_react_corners}/16 \
         fatigued_ad=16/16<=0 debunked_ad=16/16<=0"
    );
    assert_eq!(fresh_pos_corners, 16);
}
