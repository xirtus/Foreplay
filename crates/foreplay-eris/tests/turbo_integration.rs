//! End-to-end integration tests for live `World` / `City` turbo mode
//! (`M2 PhaseWheel` + `M3 CityRumorBoard` + `M5 CitizenFeelSoa` + `M4 TwoTierCity`).

use foreplay_eris::living::{
    World,
    city::City,
    life::DAY,
};
use std::time::Instant;

fn living_count(w: &World) -> usize {
    (0..w.beings.len() as u32)
        .filter(|&id| w.is_person(id) && w.beings[id as usize].alive)
        .count()
}

#[test]
fn ten_seed_turbo_world_preserves_money_causes_and_demographics_within_2pct() {
    let seeds = [1u64, 2, 3, 7, 11, 13, 19, 23, 29, 37];
    let (mut stock_pop, mut turbo_pop) = (0usize, 0usize);
    let (mut stock_events, mut turbo_events) = (0usize, 0usize);
    let (mut stock_ms, mut turbo_ms) = (0.0f64, 0.0f64);
    let (mut total_posts, mut total_learned) = (0u64, 0u64);

    for &seed in &seeds {
        let mut ws = World::small(seed);
        let m0 = ws.all_money();
        let t0 = Instant::now();
        ws.advance(4 * DAY);
        stock_ms += t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(ws.all_money(), m0, "stock money drift seed={seed}");
        stock_pop += living_count(&ws);
        stock_events += ws.book.events.len();

        let mut wt = World::small(seed);
        wt.enable_turbo();
        assert!(wt.is_turbo());
        let mt0 = Instant::now();
        wt.advance(4 * DAY);
        let _wakes = wt.sweep_feel_batch();
        turbo_ms += mt0.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(wt.all_money(), m0, "turbo money drift seed={seed}");
        for (i, ev) in wt.book.events.iter().enumerate() {
            if ev.cause != 0 {
                assert!(
                    (ev.cause as usize) < i,
                    "seed={seed}: cause {} does not precede event {i}",
                    ev.cause
                );
            }
        }
        let (posts, learned) = wt.rumor_stats();
        total_posts += posts;
        total_learned += learned;
        turbo_pop += living_count(&wt);
        turbo_events += wt.book.events.len();
    }

    let pop_rel = (turbo_pop as f64 - stock_pop as f64).abs() / stock_pop.max(1) as f64;
    let ev_rel = (turbo_events as f64 - stock_events as f64).abs() / stock_events.max(1) as f64;
    println!(
        "[10-SEED PARITY] stock_pop={stock_pop} turbo_pop={turbo_pop} (diff={:.3}%) | stock_ev={stock_events} turbo_ev={turbo_events} (diff={:.2}%) | rumors posts={total_posts} learned={total_learned} | stock={stock_ms:.2}ms turbo={turbo_ms:.2}ms",
        pop_rel * 100.0,
        ev_rel * 100.0,
    );
    assert_eq!(
        turbo_pop, stock_pop,
        "non-lossy turbo must preserve exact 10-seed population"
    );
    assert_eq!(
        turbo_events, stock_events,
        "non-lossy turbo must preserve exact 10-seed event count"
    );
    assert!(total_posts > 0, "rumor board should record posted events");
}

#[test]
fn turbo_world_is_deterministic_across_repeated_runs() {
    let run = || {
        let mut w = World::small(42);
        w.enable_turbo();
        w.advance(3 * DAY);
        let money = w.all_money();
        let pop = living_count(&w);
        let evs = w.book.events.len();
        let rumors = w.rumor_stats();
        let digest = (0..w.beings.len() as u32)
            .filter(|&id| w.is_person(id))
            .fold(0xcbf2_9ce4_8422_2325u64, |h, id| {
                let p = w.who(id);
                h.wrapping_mul(0x100_0000_01b3) ^ u64::from(id) ^ (p.money as u64)
            });
        (money, pop, evs, rumors, digest)
    };
    let a = run();
    let b = run();
    assert_eq!(a, b, "turbo World must be 100% deterministic");
}

#[test]
fn live_city_two_tier_1_2m_and_10m_conserve_exact_state() {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let (mut c12, ms12) = City::run_two_tier_days(1057, 1_200_000, 300, 4, 3, threads);
    let chk12 = c12.conservation_invariants();
    assert!(chk12.is_exact(), "1.2M drift: {chk12:?}");
    let pre_money = c12.summary(50).total_money_cents;
    let pre_pop = c12.summary(50).living;
    {
        let w = c12.visit_quarter(50);
        assert_eq!(living_count(w) as u64, pre_pop);
        assert_eq!(w.all_money(), pre_money);
    }
    c12.unvisit_quarter(50);
    assert!(c12.conservation_invariants().is_exact());

    let (c10, ms10) = City::run_two_tier_days(1058, 10_000_000, 300, 4, 2, threads);
    let chk10 = c10.conservation_invariants();
    assert!(chk10.is_exact(), "10M drift: {chk10:?}");
    println!(
        "[CITY TWO-TIER] 1.2M={ms12:.2} ms/d (pop_err={} money_err={}) | 10M={ms10:.2} ms/d (pop_err={} money_err={})",
        chk12.pop_err, chk12.money_err_cents, chk10.pop_err, chk10.money_err_cents,
    );
}

#[test]
fn turbo_fold_unfold_preserves_phase_wheel_alarms_and_activity() {
    let run = |turbo: bool| {
        let mut w = World::small(19);
        if turbo {
            w.enable_turbo();
        }
        w.advance(DAY);
        let land = w.land.clone();
        let bytes = w.fold();
        let mut w = World::unfold(land, &bytes);
        if turbo {
            w.enable_turbo();
        }
        w.advance(2 * DAY);
        (living_count(&w), w.book.events.len(), w.all_money())
    };
    let (s_pop, s_ev, s_money) = run(false);
    let (t_pop, t_ev, t_money) = run(true);
    assert_eq!(t_money, s_money, "money must match across fold/unfold");
    let pop_rel = (t_pop as f64 - s_pop as f64).abs() / s_pop.max(1) as f64;
    let ev_rel = (t_ev as f64 - s_ev as f64).abs() / s_ev.max(1) as f64;
    println!(
        "[FOLD ROUNDTRIP] stock=({s_pop}p, {s_ev}ev) turbo=({t_pop}p, {t_ev}ev) pop_diff={:.2}% ev_diff={:.2}%",
        pop_rel * 100.0,
        ev_rel * 100.0,
    );
    assert_eq!(t_pop, s_pop, "exact pop must match across fold/unfold");
    assert_eq!(t_ev, s_ev, "exact event count must match across fold/unfold");
}

#[test]
fn drain_all_live_counts_pops_exactly_once() {
    use foreplay_eris::living::wheel::{DueWake, PhaseWheel};
    let mut w = PhaseWheel::new(16);
    w.push_wake(1, 100.0);
    w.push_wake(2, 1000.0);
    w.push_wake(3, 5.0 * DAY as f64); // overflow
    w.push_wake(1, 500.0); // supersedes agent 1
    let mut out: Vec<DueWake> = Vec::new();
    let n = w.drain_all_live(&mut out);
    assert_eq!(n, 3);
    assert_eq!(out.len(), 3);
    let (pushes, pops, stale) = w.stats();
    assert_eq!(pushes, 4);
    assert_eq!(pops, 3, "live_pops must not double-count bucket wakes");
    assert_eq!(stale, 1);
}

#[test]
fn sweep_feel_batch_is_read_only_and_preserves_starvation_and_felt() {
    let mut w = World::small(13);
    w.enable_turbo();
    w.advance(DAY);
    let id = (0..w.beings.len() as u32)
        .find(|&i| w.is_person(i) && w.beings[i as usize].alive)
        .expect("living person");
    w.beings[id as usize].hunger = 1.25;
    w.beings[id as usize].tired = 1.15;
    let felt_before = w.beings[id as usize].felt;
    let _wakes = w.sweep_feel_batch();
    assert!((w.beings[id as usize].hunger - 1.25).abs() < 1e-6);
    assert!((w.beings[id as usize].tired - 1.15).abs() < 1e-6);
    assert_eq!(w.beings[id as usize].felt, felt_before);
}
