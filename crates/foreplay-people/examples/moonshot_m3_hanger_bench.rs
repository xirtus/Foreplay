// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Benchmark comparing baseline `Hanger::hang` vs Moonshot M3 2-level `Hanger::hang_multigrid`.
//!
//! Usage:
//!   cargo run --release --offline -p foreplay-people --example moonshot_m3_hanger_bench [-- --json]

use foreplay_people::closet::garment;
use foreplay_people::hanger::Hanger;
use foreplay_people::{Motion, Person, PersonRecipe};
use std::time::Instant;

fn main() {
    let emit_json = std::env::args().any(|a| a == "--json");
    let p = Person::new(&PersonRecipe::woman(1, 1.70, 60.0)).expect("person");
    let pose = Motion::Idle.pose(&p.anatomy, 0.0);
    let skirt = *garment("skater skirt").expect("skirt");
    let top = *garment("tank top").expect("top");
    let tee = *garment("t-shirt").expect("tee");
    let target_edge = 0.030_f32;

    // Baseline Hanger::hang
    let mut base = Hanger::default();
    let t0 = Instant::now();
    let b1 = base
        .hang(&p, &pose, &[skirt, top], 0.0, target_edge, &mut |_| true)
        .unwrap()
        .unwrap();
    let base_first_ms = t0.elapsed().as_secs_f32() * 1000.0;
    let b1_c = b1.cloth.crossings();

    let t1 = Instant::now();
    let b2 = base
        .hang(
            &p,
            &pose,
            &[skirt.dyed([0.9, 0.0, 0.3]), top],
            0.0,
            target_edge,
            &mut |_| true,
        )
        .unwrap()
        .unwrap();
    let base_dyed_ms = t1.elapsed().as_secs_f32() * 1000.0;
    let b2_c = b2.cloth.crossings();

    let t2 = Instant::now();
    let b3 = base
        .hang(&p, &pose, &[skirt, tee], 0.0, target_edge, &mut |_| true)
        .unwrap()
        .unwrap();
    let base_swap_top_ms = t2.elapsed().as_secs_f32() * 1000.0;
    let b3_c = b3.cloth.crossings();

    // Moonshot M3 Hanger::hang_multigrid
    let mut mg = Hanger::default();
    let t3 = Instant::now();
    let m1 = mg
        .hang_multigrid(&p, &pose, &[skirt, top], 0.0, target_edge, &mut |_| true)
        .unwrap()
        .unwrap();
    let mg_first_ms = t3.elapsed().as_secs_f32() * 1000.0;
    let m1_c = m1.cloth.crossings();

    let t4 = Instant::now();
    let m2 = mg
        .hang_multigrid(
            &p,
            &pose,
            &[skirt.dyed([0.9, 0.0, 0.3]), top],
            0.0,
            target_edge,
            &mut |_| true,
        )
        .unwrap()
        .unwrap();
    let mg_dyed_ms = t4.elapsed().as_secs_f32() * 1000.0;
    let m2_c = m2.cloth.crossings();

    let t5 = Instant::now();
    let m3 = mg
        .hang_multigrid(&p, &pose, &[skirt, tee], 0.0, target_edge, &mut |_| true)
        .unwrap()
        .unwrap();
    let mg_swap_top_ms = t5.elapsed().as_secs_f32() * 1000.0;
    let m3_c = m3.cloth.crossings();

    let all_crossings = b1_c + b2_c + b3_c + m1_c + m2_c + m3_c;
    let mg_crossings = m1_c + m2_c + m3_c;
    let first_speedup_x = base_first_ms / mg_first_ms.max(1e-6);
    let swap_speedup_x = base_swap_top_ms / mg_swap_top_ms.max(1e-6);
    let speedup_x =
        (base_first_ms + base_swap_top_ms) / (mg_first_ms + mg_swap_top_ms).max(1e-6);

    let verdict = if mg_first_ms < 1000.0 && mg_swap_top_ms < 1000.0 && all_crossings == 0 {
        "GO"
    } else if mg_crossings == 0 && (mg_first_ms < base_first_ms || mg_swap_top_ms < base_swap_top_ms)
    {
        "PARTIAL"
    } else {
        "NO_GO"
    };

    if emit_json {
        println!(
            "{{\"target_edge_m\": {target_edge:.3}, \"base\": {{\"first_ms\": {base_first_ms:.1}, \"dyed_ms\": {base_dyed_ms:.1}, \"swap_top_ms\": {base_swap_top_ms:.1}, \"crossings\": [{b1_c}, {b2_c}, {b3_c}]}}, \"multigrid\": {{\"first_ms\": {mg_first_ms:.1}, \"dyed_ms\": {mg_dyed_ms:.1}, \"swap_top_ms\": {mg_swap_top_ms:.1}, \"crossings\": [{m1_c}, {m2_c}, {m3_c}]}}, \"first_ms\": {mg_first_ms:.1}, \"dyed_ms\": {mg_dyed_ms:.1}, \"swap_top_ms\": {mg_swap_top_ms:.1}, \"crossings\": {all_crossings}, \"first_speedup_x\": {first_speedup_x:.2}, \"swap_speedup_x\": {swap_speedup_x:.2}, \"speedup_x\": {speedup_x:.2}, \"verdict\": \"{verdict}\"}}"
        );
    } else {
        println!("Moonshot M3 Hanger multigrid bench (target_edge={target_edge:.3} m):");
        println!("  baseline first / dye / swap: {base_first_ms:7.1} / {base_dyed_ms:5.1} / {base_swap_top_ms:7.1} ms  (crossings={b1_c}/{b2_c}/{b3_c})");
        println!("  multigrid first / dye / swap: {mg_first_ms:6.1} / {mg_dyed_ms:5.1} / {mg_swap_top_ms:7.1} ms  (crossings={m1_c}/{m2_c}/{m3_c})");
        println!("  speedup: first={first_speedup_x:.2}x  swap={swap_speedup_x:.2}x  combined={speedup_x:.2}x");
        println!("  verdict: {verdict}");
    }
}
