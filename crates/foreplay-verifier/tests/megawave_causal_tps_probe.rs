//! Isolated run of the megawave causal/audio/sim/net/splats suite (the eighth of the
//! nine suites), without the other eight suites or their GPU/CPU load.
//!
//! It also times the exact same `CausalEcsWorld::step_ticks(1000)` scenario directly
//! (before and after the suite) so the in-suite sample can be compared with the same
//! binary's own fresh-world throughput.
//!
//! Run with:
//!   CARGO_TARGET_DIR=/tmp/foreplay-megawave-tps-target \
//!     cargo test -p foreplay-verifier --test megawave_causal_tps_probe -- --nocapture --test-threads=1

use std::time::Instant;

use foreplay_core::causal_field::{FieldCellCoord, ResponseCardId, WorldFieldCell32};
use foreplay_sim::CausalEcsWorld;

fn loadavg() -> String {
    std::process::Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_default()
}

fn tps_once() -> (f64, u64) {
    let mut ecs_a = CausalEcsWorld::new(120);
    let mut ecs_b = CausalEcsWorld::new(120);
    let c0 = WorldFieldCell32::with_card(ResponseCardId::DryTimber, 25.0);
    ecs_a
        .world_field_mut()
        .set_cell(FieldCellCoord { x: 0, y: 0, z: 0 }, c0);
    ecs_b
        .world_field_mut()
        .set_cell(FieldCellCoord { x: 0, y: 0, z: 0 }, c0);
    let t0 = Instant::now();
    ecs_a.step_ticks(1_000);
    let secs = t0.elapsed().as_secs_f64().max(1e-9);
    ecs_b.step_ticks(1_000);
    let da = ecs_a.digest();
    assert_eq!(da, ecs_b.digest());
    (1_000.0 / secs, da)
}

#[test]
fn megawave_causal_audio_sim_net_splats_suite_in_isolation() {
    println!("loadavg before: {}", loadavg());
    for i in 0..5 {
        let (tps, digest) = tps_once();
        println!(
            "same-binary standalone scenario {i}: tps={tps:8.1} digest=0x{digest:016x} loadavg={}",
            loadavg()
        );
    }
    let t = Instant::now();
    let receipt = foreplay_verifier::verify_megawave_causal_audio_sim_net_splats_suite();
    let secs = t.elapsed().as_secs_f64();
    println!(
        "isolated suite: {} cases={} invariants_held={} in {secs:.2}s loadavg after: {}",
        receipt.suite_name,
        receipt.cases_executed,
        receipt.invariants_held,
        loadavg()
    );
    for i in 0..3 {
        let (tps, _) = tps_once();
        println!(
            "same-binary standalone scenario after suite {i}: tps={tps:8.1} loadavg={}",
            loadavg()
        );
    }
    assert!(receipt.cases_executed > 0, "suite executed 0 cases");
    assert!(
        receipt.invariants_held,
        "suite '{}' invariants failed",
        receipt.suite_name
    );
}
