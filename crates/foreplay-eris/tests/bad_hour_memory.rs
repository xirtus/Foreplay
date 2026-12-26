//! Tests and 12-seed 3-phase watering-hole benchmark for plain 8-slot bad-hour memory.

use core::mem::size_of;
use foreplay_eris::living::hours::{
    HerdStrategy, HourMemoryBank, StreetHourBook, choose_visit_hour, run_watering_hole_experiment,
};
use foreplay_eris::living::voice::BadHourMemory;

const SEEDS_12: [u64; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];

#[test]
fn bad_hour_memory_is_eight_bytes() {
    assert_eq!(size_of::<BadHourMemory>(), 8);
}

#[test]
fn hour_memory_bank_stays_sparse_shares_and_warns() {
    let mut bank = HourMemoryBank::new();
    assert!(bank.is_empty());
    assert_eq!(bank.len(), 0);
    assert_eq!(bank.risk_at(42, 7, 19.5), 0.0);
    assert_eq!(bank.worst_warning(42, 7), None);

    // Calm / invalid writes do not allocate entries.
    bank.record_bad(42, 7, 19.5, 0.0);
    bank.record_bad(42, 7, 19.5, f32::NAN);
    bank.record_bad(42, 7, 19.5, -0.5);
    assert_eq!(bank.len(), 0);

    // best_hour on an unrecorded pair stays sparse.
    let calm_h = bank.best_hour(99, 7, 19.5, 1, 0.0, 1.0, 0.25);
    assert_eq!(bank.len(), 0);
    assert_eq!(BadHourMemory::bin_of(calm_h), 6);

    bank.record_bad(1, 7, 19.5, 0.8);
    assert_eq!(bank.len(), 1);
    let (bin, score) = bank.worst_warning(1, 7).expect("warning present");
    assert_eq!(bin, 6);
    assert!(score > 0.75, "score={score}");

    // Group sharing propagates the peak warning cleanly without losing sparsity.
    bank.share_within_group(&[1, 2, 3], 7, 0.5);
    assert_eq!(bank.len(), 3);
    let shared_risk = bank.risk_at(2, 7, 19.5);
    assert!((shared_risk - 0.4).abs() < 0.02, "shared_risk={shared_risk}");
    assert_eq!(bank.risk_at(2, 8, 19.5), 0.0);

    // Shared group members still choose valid hours; decaying to zero prunes everything.
    let h = choose_visit_hour(&bank, 2, 7, 19.5, 7, HerdStrategy::SharedSync);
    assert_ne!(BadHourMemory::bin_of(h), 6);

    bank.decay_all(0.5);
    assert_eq!(bank.len(), 3);
    bank.decay_all(0.0);
    assert_eq!(bank.len(), 0);
    assert!(bank.is_empty());
}

#[test]
fn street_hour_book_warns_and_decays() {
    let mut book = StreetHourBook::new();
    assert!(book.is_empty());
    assert!(!book.is_bad_hour(12, 22.0, 0.0));
    assert_eq!(book.worst_hour_for_road(12), None);

    book.record_incident(12, 22.5, 0.7);
    assert_eq!(book.len(), 1);
    assert!(book.is_bad_hour(12, 22.0, 0.5));
    assert!(!book.is_bad_hour(12, 10.0, 0.1));
    assert!(!book.is_bad_hour(13, 22.0, 0.1));
    assert!(!book.is_bad_hour(12, 22.0, f32::NAN));

    let (bin, score) = book.worst_hour_for_road(12).expect("road warning");
    assert_eq!(bin, 7);
    assert!(score > 0.65, "score={score}");

    // Two 0.5 decays reduce ~0.7 to ~0.175, clearing the 0.35 threshold.
    book.decay_all(0.5);
    book.decay_all(0.5);
    assert!(!book.is_bad_hour(12, 22.0, 0.35));
    assert!(book.is_bad_hour(12, 22.0, 0.1));

    // Decaying to zero removes the road entry completely.
    book.decay_all(0.0);
    assert!(book.is_empty());
    assert_eq!(book.len(), 0);
}

#[test]
fn watering_hole_twelve_seed_comparison() {
    let primary = [
        ("None", HerdStrategy::None),
        ("Individual", HerdStrategy::Individual),
        ("SharedSync", HerdStrategy::SharedSync),
        (
            "SharedJitter(1.5h)",
            HerdStrategy::SharedJitter { jitter_hours: 1.5 },
        ),
        (
            "SharedSubwindows(4,1.5h)",
            HerdStrategy::SharedSubwindows {
                groups: 4,
                jitter_hours: 1.5,
            },
        ),
    ];

    let sweep = [
        (
            "SharedJitter(3.0h)",
            HerdStrategy::SharedJitter { jitter_hours: 3.0 },
        ),
        (
            "SharedJitter(4.5h)",
            HerdStrategy::SharedJitter { jitter_hours: 4.5 },
        ),
        (
            "SharedSubwindows(3,1.5h)",
            HerdStrategy::SharedSubwindows {
                groups: 3,
                jitter_hours: 1.5,
            },
        ),
        (
            "SharedSubwindows(4,0.0h)",
            HerdStrategy::SharedSubwindows {
                groups: 4,
                jitter_hours: 0.0,
            },
        ),
    ];

    println!("\n=== 12-seed 3-phase watering-hole experiment (24 crepuscular animals, 60 days) ===");
    println!(
        "{:<26} {:>7} {:>7} {:>9} {:>7} {:>10}",
        "Strategy", "dusk%", "dawn%", "adaptive%", "bytes", "ns/update"
    );
    println!("{}", "-".repeat(72));

    let mut reports = Vec::new();
    for (label, strategy) in primary {
        let r = run_watering_hole_experiment(&SEEDS_12, strategy);
        assert_eq!(r.memory_bytes, 8);
        assert_eq!(r.seeds, 12);
        println!(
            "{:<26} {:>6.2}% {:>6.2}% {:>8.2}% {:>7} {:>10.1}",
            label, r.dusk_pct, r.dawn_pct, r.adaptive_pct, r.memory_bytes, r.ns_per_update
        );
        reports.push(r);
    }

    println!("{}", "-".repeat(72));
    for (label, strategy) in sweep {
        let r = run_watering_hole_experiment(&SEEDS_12, strategy);
        println!(
            "{:<26} {:>6.2}% {:>6.2}% {:>8.2}% {:>7} {:>10.1}",
            label, r.dusk_pct, r.dawn_pct, r.adaptive_pct, r.memory_bytes, r.ns_per_update
        );
    }

    let none = reports[0];
    let individual = reports[1];
    let shared_sync = reports[2];
    let shared_jitter = reports[3];
    let shared_subwindows = reports[4];

    assert!(
        individual.dusk_pct < none.dusk_pct,
        "Individual dusk {:.2}% should beat None {:.2}%",
        individual.dusk_pct,
        none.dusk_pct
    );
    assert!(
        individual.dawn_pct < none.dawn_pct,
        "Individual dawn {:.2}% should beat None {:.2}%",
        individual.dawn_pct,
        none.dawn_pct
    );
    assert!(
        individual.adaptive_pct < none.adaptive_pct,
        "Individual adaptive {:.2}% should beat None {:.2}%",
        individual.adaptive_pct,
        none.adaptive_pct
    );

    println!(
        "\nSummary deltas vs SharedSync ({:.2}% adaptive): SharedJitter(1.5h)={:.2}%, SharedSubwindows(4,1.5h)={:.2}%",
        shared_sync.adaptive_pct, shared_jitter.adaptive_pct, shared_subwindows.adaptive_pct
    );
}
