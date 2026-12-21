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

use foreplay_core::causal_field::{FieldCellCoord, ResponseCardId, WorldFieldCell32};
use foreplay_sim::CausalEcsWorld;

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
        assert_eq!(da, expected_digest, "digest changed vs warmup on sample {i}");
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
