//! A being that knows nothing but that it is running down.

use foreplay_eris::cradle::{Cradle, ENERGY, Moment};

/// Seconds it lives, at most an hour.
fn life(seed: u64, remembers: bool) -> f64 {
    let mut c = Cradle::new(seed, 1);
    c.beings[0].remembers = remembers;
    while c.beings[0].alive && c.now < 3600.0 {
        c.step(0.1);
    }
    c.now
}

#[test]
fn finding_out_what_helps_keeps_it_alive() {
    let mean = |remembers| (0..40).map(|s| life(s, remembers)).sum::<f64>() / 40.0;
    let (with, without) = (mean(true), mean(false));
    println!("lives {with:.0} s with memory and {without:.0} s without");
    assert!(with > 3.0 * without, "{with:.0} s against {without:.0} s");
}

#[test]
fn it_finds_the_battery_whatever_it_looks_like() {
    let mut looks = [false; 5];
    for seed in 0..60 {
        let mut c = Cradle::new(seed, 1);
        let battery = (0..5).find(|&l| c.truth[l][ENERGY] > 0.2).unwrap();
        while c.beings[0].alive && c.now < 1200.0 {
            c.step(0.1);
        }
        if c.now >= 1200.0 {
            assert!(c.beings[0].lore.of(battery as u32).unwrap().change[ENERGY] > 0.2);
            looks[battery] = true;
        }
    }
    assert!(looks.iter().all(|l| *l), "{looks:?}");
}

#[test]
fn a_discovery_spreads_by_watching() {
    let seen = (0..10).filter(|&seed| {
        let mut c = Cradle::new(seed, 6);
        for _ in 0..3000 {
            c.step(0.1);
        }
        c.story.iter().any(|s| matches!(s.2, Moment::Saw { .. }))
    });
    assert!(seen.count() >= 8);
}

#[test]
fn the_same_seed_is_the_same_life() {
    let run = || {
        let mut c = Cradle::new(9, 3);
        for _ in 0..5000 {
            c.step(0.1);
        }
        (
            c.story.len(),
            c.beings.iter().map(|b| b.at).collect::<Vec<_>>(),
        )
    };
    assert_eq!(run(), run());
}
