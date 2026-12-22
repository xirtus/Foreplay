//! Isolated reproduction and repeated measurement of the megawave suite's
//! `CausalEcsWorld::step_ticks(1000)` throughput gate.
//!
//! The verifier builds two fresh 120 Hz worlds, sets one `DryTimber` cell in each,
//! times `ecs_a.step_ticks(1000)` once, and requires `tps >= 10_000` plus equal
//! digests. This harness uses *exactly* that scenario and repeats it on fresh
//! worlds so the distribution (not a single sample) is visible.
//!
//! Run with:
//!   CARGO_TARGET_DIR=/tmp/foreplay-megawave-tps-target \
//!     cargo test -p foreplay-sim --test causal_ecs_tps_bench -- --nocapture --test-threads=1

use std::time::Instant;

use foreplay_core::causal_field::{
    FieldCellCoord, ResponseCardId, ResponseEnv, ResponsePalette, WorldField, WorldFieldCell32,
};
use foreplay_sim::{CausalEcsWorld, CausalFieldClockState};

fn verifier_scenario() -> CausalEcsWorld {
    let mut ecs = CausalEcsWorld::new(120);
    let c0 = WorldFieldCell32::with_card(ResponseCardId::DryTimber, 25.0);
    ecs.world_field_mut()
        .set_cell(FieldCellCoord { x: 0, y: 0, z: 0 }, c0);
    ecs
}

fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }
}

fn loadavg() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next().map(str::to_owned))
        .unwrap_or_else(|| {
            std::process::Command::new("sysctl")
                .args(["-n", "vm.loadavg"])
                .output()
                .ok()
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
                .unwrap_or_default()
        })
}

#[test]
fn causal_ecs_step_ticks_1000_repeated_verifier_scenario() {
    let samples = 12usize;
    let warmup = verifier_scenario();
    let expected_digest = {
        let mut w = warmup;
        w.step_ticks(1_000);
        w.digest()
    };

    println!("loadavg before: {}", loadavg());
    let mut tpss: Vec<f64> = Vec::with_capacity(samples);
    for i in 0..samples {
        let mut ecs_a = verifier_scenario();
        let mut ecs_b = verifier_scenario();
        let t0 = Instant::now();
        ecs_a.step_ticks(1_000);
        let secs = t0.elapsed().as_secs_f64().max(1e-9);
        let tps = 1_000.0 / secs;
        let da = ecs_a.digest();
        ecs_b.step_ticks(1_000);
        let db = ecs_b.digest();
        assert_eq!(da, db, "determinism digest mismatch on sample {i}");
        assert_eq!(
            da, expected_digest,
            "digest changed vs warmup on sample {i}"
        );
        tpss.push(tps);
        println!(
            "sample {i:2}: {secs:.6}s  tps={tps:8.1}  digest=0x{da:016x}  loadavg={}",
            loadavg()
        );
    }
    println!(
        "TPS summary: n={samples} min={:.1} median={:.1} max={:.1} threshold=10000",
        tpss.iter().copied().fold(f64::INFINITY, f64::min),
        median(&tpss),
        tpss.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    );
    println!("loadavg after: {}", loadavg());
}

/// Single cold sample in a fresh process: run this test alone with `--exact` and
/// repeat from the shell to see the cold-start distribution of the one-shot gate.
#[test]
fn causal_ecs_step_ticks_1000_cold_single_sample() {
    let mut ecs_a = verifier_scenario();
    let mut ecs_b = verifier_scenario();
    let t0 = Instant::now();
    ecs_a.step_ticks(1_000);
    let secs = t0.elapsed().as_secs_f64().max(1e-9);
    let tps = 1_000.0 / secs;
    let da = ecs_a.digest();
    ecs_b.step_ticks(1_000);
    let db = ecs_b.digest();
    println!(
        "cold single sample: {secs:.6}s tps={tps:8.1} deterministic={} digest=0x{da:016x} loadavg={}",
        da == db,
        loadavg()
    );
    assert_eq!(da, db);
}

/// Where does the time go? Time the same 1000-tick loop under configurations that
/// switch off one part at a time. All timings use public API only.
#[test]
fn causal_ecs_step_ticks_1000_breakdown() {
    const N: usize = 5;
    println!("loadavg before breakdown: {}", loadavg());

    // 1. Construction cost (not part of the gate).
    let mut construct = Vec::new();
    for _ in 0..N {
        let t = Instant::now();
        let w = CausalEcsWorld::new(120);
        std::hint::black_box(&w);
        construct.push(t.elapsed().as_secs_f64());
    }
    println!(
        "construct new(120): median {:.1} us",
        median(&construct) * 1e6
    );

    // 2. Blank world (no populated cells): pure schedule + system-param overhead.
    let mut blank = Vec::new();
    for _ in 0..N {
        let mut w = CausalEcsWorld::new(120);
        let t = Instant::now();
        w.step_ticks(1_000);
        blank.push(1_000.0 / t.elapsed().as_secs_f64().max(1e-9));
    }

    // 3. Verifier scenario with the clock disabled: schedule overhead plus the
    //    step_causal_field_system fast path, no WorldField::step at all.
    let mut clock_disabled = Vec::new();
    for _ in 0..N {
        let mut w = verifier_scenario();
        w.world_mut()
            .resource_mut::<CausalFieldClockState>()
            .enabled = false;
        let t = Instant::now();
        w.step_ticks(1_000);
        clock_disabled.push(1_000.0 / t.elapsed().as_secs_f64().max(1e-9));
    }

    // 4. Verifier scenario enabled.
    let mut enabled = Vec::new();
    for _ in 0..N {
        let mut w = verifier_scenario();
        let t = Instant::now();
        w.step_ticks(1_000);
        enabled.push(1_000.0 / t.elapsed().as_secs_f64().max(1e-9));
    }

    // 5. Direct WorldField::step 250x == the 1/30 Hz causal steps of 1000 ticks at 120 Hz.
    let palette = ResponsePalette::curated_default();
    let env = ResponseEnv::default();
    let mut direct = Vec::new();
    for _ in 0..N {
        let mut wf = WorldField::new(1.0);
        wf.set_cell(
            FieldCellCoord { x: 0, y: 0, z: 0 },
            WorldFieldCell32::with_card(ResponseCardId::DryTimber, 25.0),
        );
        let t = Instant::now();
        for _ in 0..250 {
            wf.step(1.0 / 30.0, &palette, &env);
        }
        direct.push(1_000.0 / t.elapsed().as_secs_f64().max(1e-9));
    }

    // 6. Cost of the digest call itself (not inside the timed window in the gate).
    let mut w = verifier_scenario();
    w.step_ticks(1_000);
    let t = Instant::now();
    let d = std::hint::black_box(w.digest());
    println!(
        "digest after 1000 ticks: {:.1} us (0x{d:016x})",
        t.elapsed().as_secs_f64() * 1e6
    );

    for (label, samples) in [
        ("blank (no populated cells)", &blank),
        ("clock disabled (schedule only)", &clock_disabled),
        ("enabled verifier scenario", &enabled),
        ("direct WorldField::step x250", &direct),
    ] {
        let min = samples.iter().copied().fold(f64::INFINITY, f64::min);
        println!(
            "{label:34} min={min:9.1} median={:9.1} max={:9.1} tps  samples={:?}",
            median(samples),
            samples.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            samples
                .iter()
                .map(|v| format!("{v:.0}"))
                .collect::<Vec<_>>()
        );
    }
    println!("loadavg after breakdown: {}", loadavg());
}
