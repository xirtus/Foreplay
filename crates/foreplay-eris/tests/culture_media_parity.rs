// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Honest parity verification between [`CultureField::eval`] (32-byte town summary)
//! and exact per-meme [`TownMedia::react`] across all 6 [`MemeKind`]s, all 5
//! [`OutletKind`]s, fatigue/backlash sweeps, hourly decay, and trait corners.

use foreplay_eris::society::{
    ActiveMeme, CULTURE_AXES, CultureField, DUAL_CULTURE_LANES, DualCultureField, MemeKind,
    OutletKind, PersonaTraits, SPLIT_KIND_LANES, SplitCultureField, TownMedia,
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

fn evaluate_split_population(
    media: &TownMedia,
    residents: &[PersonaTraits],
) -> (ParityStats, f64) {
    let field = SplitCultureField::from_town(media, 0);
    assert_eq!(field, SplitCultureField::from_memes(media.active_in(0)));
    let dual_proj = field.to_dual();
    let dual_ref = DualCultureField::from_town(media, 0);
    for lane in 0..DUAL_CULTURE_LANES {
        let diff = (f64::from(dual_proj.channels[lane]) - f64::from(dual_ref.channels[lane])).abs();
        assert!(
            diff < 1e-6,
            "to_dual channel[{lane}] drift: proj={} ref={} diff={diff:.3e}",
            dual_proj.channels[lane],
            dual_ref.channels[lane],
        );
    }

    let mut eval_scores = Vec::with_capacity(residents.len());
    let mut react_scores = Vec::with_capacity(residents.len());
    let mut max_abs_err = 0.0_f64;
    let mut agree = 0usize;
    let mut eval_min = f64::INFINITY;
    let mut eval_max = f64::NEG_INFINITY;
    let mut react_min = f64::INFINITY;
    let mut react_max = f64::NEG_INFINITY;

    for &traits in residents {
        let pos_w = SplitCultureField::npc_pos_weights(traits);
        let neg_w = SplitCultureField::npc_neg_weights(traits);
        let ev = field.eval(&pos_w, &neg_w);
        assert_eq!(ev, field.eval_traits(traits));
        assert!(
            ev.is_finite() && (-1.0..=1.0).contains(&ev),
            "SplitCultureField::eval out of finite [-1, 1]: {ev}"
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

    (
        ParityStats {
            pearson_r: pearson_r(&eval_scores, &react_scores),
            spearman_rho: spearman_rho(&eval_scores, &react_scores),
            sign_agree_pct: 100.0 * agree as f64 / residents.len() as f64,
            eval_min,
            eval_max,
            react_min,
            react_max,
        },
        max_abs_err,
    )
}

#[test]
fn split_culture_field_vs_town_media_react_parity() {
    assert_eq!(SPLIT_KIND_LANES, 6);
    assert_eq!(std::mem::size_of::<SplitCultureField>(), 64);
    assert_eq!(std::mem::align_of::<SplitCultureField>(), 64);
    assert_eq!(std::mem::size_of::<DualCultureField>(), 32);

    let mut population: Vec<PersonaTraits> = (0..RESIDENT_COUNT)
        .map(|id| PersonaTraits::from_resident(id, 0))
        .collect();
    population.extend_from_slice(&all_trait_corners());

    // 1. Pure-positive climate (all 6 MemeKinds, 5 OutletKinds).
    let pos_media = build_positive_town_media();
    // 2. Mixed positive + negative climate (fatigued ProductAd + debunked Rumor).
    let mixed_media = build_mixed_town_media();
    let mixed_split = SplitCultureField::from_town(&mixed_media, 0);
    assert!(mixed_split.backlash_for(MemeKind::ProductAd) < 0.0);
    assert!(mixed_split.backlash_for(MemeKind::Rumor) < 0.0);
    assert_eq!(mixed_split.backlash_for(MemeKind::News), 0.0);
    assert_eq!(mixed_split.backlash_for(MemeKind::TrafficAlert), 0.0);
    assert_eq!(mixed_split.backlash_for(MemeKind::SupplyAlert), 0.0);
    assert_eq!(mixed_split.backlash_for(MemeKind::Cultural), 0.0);
    assert!(mixed_split.positive_for(MemeKind::ProductAd) > 0.0);
    assert!(mixed_split.positive_for(MemeKind::Cultural) > 0.0);

    // 3. NEG_6 (pure negative across all 6 kinds; CultureField previously collapsed to r=0.3368).
    let (neg_6, _) = build_negative_town_media();
    let neg_6_split = SplitCultureField::from_town(&neg_6, 0);
    for kind in [
        MemeKind::News,
        MemeKind::TrafficAlert,
        MemeKind::SupplyAlert,
        MemeKind::ProductAd,
        MemeKind::Rumor,
        MemeKind::Cultural,
    ] {
        assert_eq!(neg_6_split.positive_for(kind), 0.0);
        assert!(
            neg_6_split.backlash_for(kind) < 0.0,
            "NEG_6 must preserve per-kind backlash lane for {kind:?}"
        );
    }

    // 4. NEG_3_INTR@18h (decayed 18h interrupts; CultureField previously collapsed to r=0.0809).
    let mut neg_3_18h = neg_6.clone();
    for _ in 0..18 {
        neg_3_18h.decay_hour();
    }
    assert_eq!(neg_3_18h.active_in(0).len(), 3);
    let neg_3_split = SplitCultureField::from_town(&neg_3_18h, 0);
    for kind in [MemeKind::News, MemeKind::TrafficAlert, MemeKind::SupplyAlert] {
        assert!(neg_3_split.backlash_for(kind) < 0.0);
    }
    for kind in [MemeKind::ProductAd, MemeKind::Rumor, MemeKind::Cultural] {
        assert_eq!(neg_3_split.backlash_for(kind), 0.0);
    }

    for (name, media) in [
        ("POS_12", &pos_media),
        ("MIX_7", &mixed_media),
        ("NEG_6", &neg_6),
        ("NEG_3_INTR@18h", &neg_3_18h),
    ] {
        let (stats, max_abs_err) = evaluate_split_population(media, &population);
        println!(
            "SPLIT_PARITY {name:14} (active={:2}, n={}): max_abs_err={max_abs_err:.3e} \
             pearson_r={:.6} spearman_rho={:.6} sign_agree={:.2}% \
             eval=[{:.4}, {:.4}] react=[{:.4}, {:.4}]",
            media.active_in(0).len(),
            population.len(),
            stats.pearson_r,
            stats.spearman_rho,
            stats.sign_agree_pct,
            stats.eval_min,
            stats.eval_max,
            stats.react_min,
            stats.react_max,
        );
        assert!(
            max_abs_err < 1e-5,
            "SPLIT_PARITY {name}: max_abs_err {max_abs_err:.3e} >= 1e-5"
        );
        assert!(
            stats.pearson_r >= 0.9999,
            "SPLIT_PARITY {name}: pearson_r {:.6} < 0.9999",
            stats.pearson_r
        );
        assert!(
            stats.spearman_rho >= 0.9999,
            "SPLIT_PARITY {name}: spearman_rho {:.6} < 0.9999",
            stats.spearman_rho
        );
        assert_eq!(
            stats.sign_agree_pct, 100.0,
            "SPLIT_PARITY {name}: sign_agree {:.2}% != 100.0%",
            stats.sign_agree_pct
        );
    }

    // 5. Empty town -> exact 0.0 across all 16 corners.
    let empty = TownMedia::new();
    let empty_split = SplitCultureField::from_town(&empty, 0);
    assert_eq!(empty_split.to_dual(), DualCultureField::default());
    for &traits in &all_trait_corners() {
        assert_eq!(empty_split.eval_traits(traits), 0.0);
    }
}

#[test]
fn split_culture_field_deposit_decay_step_and_safety() {
    // 1. Per-kind deposit keeps positive and negative lanes separate and bounded.
    let mut field = SplitCultureField::default();
    field.deposit(MemeKind::TrafficAlert, 0.4);
    field.deposit(MemeKind::TrafficAlert, -0.3);
    field.deposit(MemeKind::ProductAd, -0.6);
    field.deposit(MemeKind::ProductAd, -0.8); // saturates at -1.0
    field.deposit(MemeKind::News, 0.7);
    field.deposit(MemeKind::News, 0.6); // saturates at 1.0
    field.deposit(MemeKind::Rumor, f32::NAN);
    field.deposit(MemeKind::Cultural, f32::INFINITY);

    assert!((field.positive_for(MemeKind::TrafficAlert) - 0.4).abs() < 1e-6);
    assert!((field.backlash_for(MemeKind::TrafficAlert) + 0.3).abs() < 1e-6);
    assert_eq!(field.backlash_for(MemeKind::ProductAd), -1.0);
    assert_eq!(field.positive_for(MemeKind::News), 1.0);
    assert_eq!(field.positive_for(MemeKind::Rumor), 0.0);
    assert_eq!(field.backlash_for(MemeKind::Rumor), 0.0);
    assert_eq!(field.positive_for(MemeKind::Cultural), 0.0);

    // Custom per-kind backlash weights distinguish ProductAd spam from TrafficAlert backlash.
    let mut ad_only_neg = [0.0_f32; CULTURE_AXES];
    ad_only_neg[SplitCultureField::kind_lane(MemeKind::ProductAd)] = 1.0;
    let mut alert_only_neg = [0.0_f32; CULTURE_AXES];
    alert_only_neg[SplitCultureField::kind_lane(MemeKind::TrafficAlert)] = 1.0;
    let zero_pos = [0.0_f32; CULTURE_AXES];
    assert_eq!(field.eval(&zero_pos, &ad_only_neg), -1.0);
    assert!((field.eval(&zero_pos, &alert_only_neg) + 0.3).abs() < 1e-6);

    // 2. Projection to DualCultureField stays strictly within valid bounds.
    let projected = field.to_dual();
    assert_eq!(projected.channels[0], 1.0); // clamped pos_interrupt
    assert_eq!(projected.channels[4], -1.0); // clamped neg_backlash

    // 3. Independent positive/negative decay preserves metadata lanes.
    let mut dfield = SplitCultureField {
        pos_axes: [0.5, 0.0, 0.0, 0.8, 0.0, 0.0, 0.25, 0.9],
        neg_axes: [-0.4, 0.0, 0.0, -0.6, 0.0, 0.0, 0.5, 0.0],
    };
    dfield.decay(0.5, 0.25);
    assert!((dfield.positive_for(MemeKind::News) - 0.25).abs() < 1e-6);
    assert!((dfield.positive_for(MemeKind::ProductAd) - 0.4).abs() < 1e-6);
    assert!((dfield.backlash_for(MemeKind::News) + 0.1).abs() < 1e-6);
    assert!((dfield.backlash_for(MemeKind::ProductAd) + 0.15).abs() < 1e-6);
    assert_eq!(dfield.active_load(), 0.25);
    assert!((dfield.mean_freshness() - 0.45).abs() < 1e-6);
    assert_eq!(dfield.interrupt_ratio(), 0.5);

    // 4. step_hour decays interrupts slower (0.96) than non-interrupts (0.94).
    let mut sfield = SplitCultureField {
        pos_axes: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.5],
        neg_axes: [-1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.5, 0.0],
    };
    sfield.step_hour();
    assert!((sfield.positive_for(MemeKind::News) - 0.96).abs() < 1e-6);
    assert!((sfield.positive_for(MemeKind::ProductAd) - 0.94).abs() < 1e-6);
    assert!((sfield.backlash_for(MemeKind::News) + 0.96).abs() < 1e-6);
    assert!((sfield.backlash_for(MemeKind::ProductAd) + 0.94).abs() < 1e-6);
    assert!((sfield.mean_freshness() - 0.45).abs() < 1e-6);

    // 5. NaN / ±inf / f32::MAX / negative-weight / metadata-lane immunity.
    let toxic_memes = [
        ActiveMeme {
            id: 1,
            town: 0,
            kind: MemeKind::News,
            outlet: OutletKind::Tv,
            edge: 1,
            freshness: f32::NAN,
            exposures: 1,
            fatigue: 0.0,
            backlash: 0.0,
            sentiment: f32::NAN,
            contradiction: 0.0,
            headline: "nan".into(),
            mutated_from: None,
        },
        ActiveMeme {
            id: 2,
            town: 0,
            kind: MemeKind::ProductAd,
            outlet: OutletKind::Ad,
            edge: u32::MAX,
            freshness: f32::INFINITY,
            exposures: 1,
            fatigue: 0.0,
            backlash: 0.0,
            sentiment: -1e38,
            contradiction: 0.0,
            headline: "neg_huge".into(),
            mutated_from: None,
        },
    ];
    let toxic_split = SplitCultureField::from_memes(&toxic_memes);
    for lane in 0..CULTURE_AXES {
        assert!(toxic_split.pos_axes[lane].is_finite());
        assert!(toxic_split.neg_axes[lane].is_finite());
    }
    let poisoned = SplitCultureField {
        pos_axes: [f32::NAN, f32::INFINITY, f32::MAX, 0.5, 0.0, 0.0, f32::NAN, -2.0],
        neg_axes: [f32::NEG_INFINITY, -1e38, -f32::MAX, -0.5, 0.0, 0.0, 2.0, f32::NAN],
    };
    let bad_w = [f32::NAN, f32::INFINITY, f32::MAX, -5.0, -1.0, 0.0, f32::NAN, f32::INFINITY];
    let v = poisoned.eval(&bad_w, &bad_w);
    assert!(v.is_finite() && (-1.0..=1.0).contains(&v));
    assert_eq!(poisoned.active_load(), 0.0);
    assert_eq!(poisoned.mean_freshness(), 0.0);
    assert_eq!(poisoned.interrupt_ratio(), 1.0);

    // Negative untrusted weights never flip backlash positive; metadata lanes are ignored.
    let clean = SplitCultureField {
        pos_axes: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        neg_axes: [0.0, 0.0, 0.0, -0.8, 0.0, 0.0, 1.0, 1.0],
    };
    assert_eq!(clean.eval(&[0.0; CULTURE_AXES], &[-1.0; CULTURE_AXES]), 0.0);
    assert_eq!(
        clean.eval(
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 100.0],
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 100.0],
        ),
        0.0
    );
}
