// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Benchmark comparing baseline `Hanger::hang` vs Moonshot M3 2-level `Hanger::hang_multigrid`
//! with optional `--sweep` Pareto frontier exploration across `(coarse_edge, coarse_rate, down_steps)`.
//!
//! Usage:
//!   cargo run --release --offline -p foreplay-people --example moonshot_m3_hanger_bench [-- --json] [--sweep]

use foreplay_people::closet::garment;
use foreplay_people::hanger::{Hanger, MultigridTuning};
use foreplay_people::{Motion, Person, PersonRecipe};
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
struct SweepRow {
    coarse_edge_m: f32,
    coarse_rate_hz: f32,
    down_steps: usize,
    refine_steps: usize,
    first_ms: f32,
    swap_top_ms: f32,
    first_crossings: usize,
    swap_crossings: usize,
    verts: usize,
    tris: usize,
}

impl SweepRow {
    fn total_crossings(&self) -> usize {
        self.first_crossings + self.swap_crossings
    }

    fn combined_ms(&self) -> f32 {
        self.first_ms + self.swap_top_ms
    }

    fn to_json(&self) -> String {
        let coarse_edge_m = self.coarse_edge_m;
        let coarse_rate_hz = self.coarse_rate_hz;
        let down_steps = self.down_steps;
        let refine_steps = self.refine_steps;
        let first_ms = self.first_ms;
        let swap_top_ms = self.swap_top_ms;
        let c1 = self.first_crossings;
        let c2 = self.swap_crossings;
        let total_crossings = self.total_crossings();
        let verts = self.verts;
        let tris = self.tris;
        format!(
            "{{\"coarse_edge_m\": {coarse_edge_m:.3}, \"coarse_rate_hz\": {coarse_rate_hz:.1}, \"down_steps\": {down_steps}, \"refine_steps\": {refine_steps}, \"first_ms\": {first_ms:.1}, \"swap_top_ms\": {swap_top_ms:.1}, \"crossings\": [{c1}, {c2}], \"total_crossings\": {total_crossings}, \"verts\": {verts}, \"tris\": {tris}}}"
        )
    }
}

/// Compact Pareto frontier grid: `(coarse_edge_m, coarse_rate_hz, down_steps, refine_steps)`.
const SWEEP_GRID: &[(f32, f32, usize, usize)] = &[
    // Edge sweep at 660 Hz, down=24, refine=4 (promoted default is 0.060 m / 600 Hz / down=20 / refine=3)
    (0.045, 660.0, 24, 4),
    (0.046, 660.0, 24, 4),
    (0.048, 660.0, 24, 4),
    (0.050, 660.0, 24, 4),
    (0.052, 660.0, 24, 4),
    (0.056, 660.0, 24, 4),
    (0.060, 660.0, 24, 4),
    // Rate sweep at 0.048 m and 0.052 m
    (0.048, 540.0, 24, 4),
    (0.048, 600.0, 24, 4),
    (0.048, 720.0, 24, 4),
    (0.048, 900.0, 24, 4),
    (0.048, 1200.0, 24, 4),
    (0.052, 600.0, 24, 4),
    // Sub-second frontier: faster arm drop and fewer refine steps
    (0.048, 600.0, 20, 4),
    (0.050, 600.0, 20, 3),
    (0.052, 600.0, 20, 3),
    (0.056, 600.0, 20, 3),
    (0.060, 600.0, 20, 3),
];

fn main() {
    let emit_json = std::env::args().any(|a| a == "--json");
    let run_sweep = std::env::args().any(|a| a == "--sweep");
    let p = Person::new(&PersonRecipe::woman(1, 1.70, 60.0)).expect("person");
    let pose = Motion::Idle.pose(&p.anatomy, 0.0);
    let skirt = *garment("skater skirt").expect("skirt");
    let top = *garment("tank top").expect("top");
    let tee = *garment("t-shirt").expect("tee");
    let target_edge = 0.030_f32;
    let default_tuning = MultigridTuning::for_target(target_edge);

    // Baseline Hanger::hang
    let mut base = Hanger::default();
    let t0 = Instant::now();
    let b1 = base
        .hang(&p, &pose, &[skirt, top], 0.0, target_edge, &mut |_| true)
        .unwrap()
        .unwrap();
    let base_first_ms = t0.elapsed().as_secs_f32() * 1000.0;
    let b1_c = b1.cloth.crossings();
    let b1_v = b1.cloth.at.len();
    let b1_t = b1.cloth.tris.len();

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
    let b3_v = b3.cloth.at.len();
    let b3_t = b3.cloth.tris.len();

    // Moonshot M3 Hanger::hang_multigrid
    let mut mg = Hanger::default();
    let t3 = Instant::now();
    let m1 = mg
        .hang_multigrid(&p, &pose, &[skirt, top], 0.0, target_edge, &mut |_| true)
        .unwrap()
        .unwrap();
    let mg_first_ms = t3.elapsed().as_secs_f32() * 1000.0;
    let m1_c = m1.cloth.crossings();
    let m1_v = m1.cloth.at.len();
    let m1_t = m1.cloth.tris.len();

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
    let m3_v = m3.cloth.at.len();
    let m3_t = m3.cloth.tris.len();
    let mg_rate_hz = m3.cloth.rate;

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

    let mut sweep_rows = Vec::new();
    if run_sweep {
        for &(coarse_edge, coarse_rate, down_steps, refine_steps) in SWEEP_GRID {
            let tuning = MultigridTuning {
                coarse_edge,
                coarse_rate,
                down_steps,
                refine_steps,
                ..default_tuning
            };
            let mut h = Hanger::default();
            let s0 = Instant::now();
            let d1 = h
                .hang_multigrid_tuned(
                    &p,
                    &pose,
                    &[skirt, top],
                    0.0,
                    target_edge,
                    tuning,
                    &mut |_| true,
                )
                .unwrap()
                .unwrap();
            let first_ms = s0.elapsed().as_secs_f32() * 1000.0;
            let first_crossings = d1.cloth.crossings();

            let s1 = Instant::now();
            let d2 = h
                .hang_multigrid_tuned(
                    &p,
                    &pose,
                    &[skirt, tee],
                    0.0,
                    target_edge,
                    tuning,
                    &mut |_| true,
                )
                .unwrap()
                .unwrap();
            let swap_top_ms = s1.elapsed().as_secs_f32() * 1000.0;
            let swap_crossings = d2.cloth.crossings();
            assert!(
                (d2.cloth.rate - 1200.0).abs() < 1e-3,
                "cloth rate was not restored after sweep point: {}",
                d2.cloth.rate
            );

            sweep_rows.push(SweepRow {
                coarse_edge_m: coarse_edge,
                coarse_rate_hz: coarse_rate,
                down_steps,
                refine_steps,
                first_ms,
                swap_top_ms,
                first_crossings,
                swap_crossings,
                verts: d2.cloth.at.len(),
                tris: d2.cloth.tris.len(),
            });
        }
    }

    let best_zero = sweep_rows
        .iter()
        .filter(|r| r.total_crossings() == 0)
        .min_by(|a, b| a.combined_ms().total_cmp(&b.combined_ms()))
        .copied();

    if emit_json {
        let t_edge = default_tuning.coarse_edge;
        let t_rate = default_tuning.coarse_rate;
        let t_down = default_tuning.down_steps;
        let t_still = default_tuning.still_steps;
        let t_still_min = default_tuning.still_min_steps;
        let t_refine = default_tuning.refine_steps;
        let sweep_suffix = if run_sweep {
            let items: Vec<String> = sweep_rows.iter().map(SweepRow::to_json).collect();
            let best_json = best_zero.map_or_else(|| "null".to_string(), |r| r.to_json());
            format!(
                ", \"sweep\": [{}], \"best_zero_crossing\": {}",
                items.join(", "),
                best_json
            )
        } else {
            String::new()
        };
        println!(
            "{{\"target_edge_m\": {target_edge:.3}, \"tuning\": {{\"coarse_edge_m\": {t_edge:.3}, \"coarse_rate_hz\": {t_rate:.1}, \"down_steps\": {t_down}, \"still_steps\": {t_still}, \"still_min_steps\": {t_still_min}, \"refine_steps\": {t_refine}}}, \"base\": {{\"first_ms\": {base_first_ms:.1}, \"dyed_ms\": {base_dyed_ms:.1}, \"swap_top_ms\": {base_swap_top_ms:.1}, \"crossings\": [{b1_c}, {b2_c}, {b3_c}], \"verts\": [{b1_v}, {b3_v}], \"tris\": [{b1_t}, {b3_t}]}}, \"multigrid\": {{\"first_ms\": {mg_first_ms:.1}, \"dyed_ms\": {mg_dyed_ms:.1}, \"swap_top_ms\": {mg_swap_top_ms:.1}, \"crossings\": [{m1_c}, {m2_c}, {m3_c}], \"verts\": [{m1_v}, {m3_v}], \"tris\": [{m1_t}, {m3_t}], \"rate_hz\": {mg_rate_hz:.1}}}, \"first_ms\": {mg_first_ms:.1}, \"dyed_ms\": {mg_dyed_ms:.1}, \"swap_top_ms\": {mg_swap_top_ms:.1}, \"crossings\": {all_crossings}, \"verts\": {m3_v}, \"tris\": {m3_t}, \"first_speedup_x\": {first_speedup_x:.2}, \"swap_speedup_x\": {swap_speedup_x:.2}, \"speedup_x\": {speedup_x:.2}, \"verdict\": \"{verdict}\"{sweep_suffix}}}"
        );
    } else {
        println!(
            "Moonshot M3 Hanger multigrid bench (target_edge={target_edge:.3} m, coarse={:.3} m @ {:.0} Hz, down={}, refine={}):",
            default_tuning.coarse_edge,
            default_tuning.coarse_rate,
            default_tuning.down_steps,
            default_tuning.refine_steps,
        );
        println!(
            "  baseline  first / dye / swap: {base_first_ms:7.1} / {base_dyed_ms:5.1} / {base_swap_top_ms:7.1} ms  (crossings={b1_c}/{b2_c}/{b3_c}, tee={b3_v}v/{b3_t}t)"
        );
        println!(
            "  multigrid first / dye / swap: {mg_first_ms:7.1} / {mg_dyed_ms:5.1} / {mg_swap_top_ms:7.1} ms  (crossings={m1_c}/{m2_c}/{m3_c}, tee={m3_v}v/{m3_t}t, rate={mg_rate_hz:.0}Hz)"
        );
        println!(
            "  speedup: first={first_speedup_x:.2}x  swap={swap_speedup_x:.2}x  combined={speedup_x:.2}x"
        );
        println!("  verdict: {verdict}");
        if run_sweep {
            println!("\nPareto sweep (edge_m | rate_hz | down | ref | first_ms | swap_ms | xings | verts | tris):");
            for r in &sweep_rows {
                let status = if r.total_crossings() == 0
                    && r.first_ms < 1000.0
                    && r.swap_top_ms < 1000.0
                {
                    "GO<1s"
                } else if r.total_crossings() == 0 {
                    "0-xing"
                } else {
                    "CROSS"
                };
                println!(
                    "  {:.3} | {:6.0} | {:4} | {:3} | {:8.1} | {:7.1} | {:2}/{:<2} | {:5} | {:5} | {status}",
                    r.coarse_edge_m,
                    r.coarse_rate_hz,
                    r.down_steps,
                    r.refine_steps,
                    r.first_ms,
                    r.swap_top_ms,
                    r.first_crossings,
                    r.swap_crossings,
                    r.verts,
                    r.tris,
                );
            }
            if let Some(best) = best_zero {
                println!(
                    "  best 0-crossing: edge={:.3}m rate={:.0}Hz down={} ref={} -> first={:.1}ms swap={:.1}ms ({}v/{}t)",
                    best.coarse_edge_m,
                    best.coarse_rate_hz,
                    best.down_steps,
                    best.refine_steps,
                    best.first_ms,
                    best.swap_top_ms,
                    best.verts,
                    best.tris,
                );
            }
        }
    }
}
