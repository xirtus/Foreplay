// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Adversarial parity oracle, timestep-invariance verifier, and 10k-resident
//! speedup benchmark for `MacroTraffic::step_edges` ρ-orbit cycle-collapse
//! + frozen-edge cache.

use foreplay_eris::society::{
    DriverState, HostIncident, MacroTraffic, RoadGraph, SimpleEdge, SimpleRoadGraph, SupplyLedger,
};
use std::hint::black_box;
use std::time::Instant;

/// Verbatim unaccelerated hop-by-hop reference oracle (in `f64` time arithmetic)
/// matching the pre-optimization `MacroTraffic::step_edges` semantics.
fn naive_step_edges(
    traffic: &mut MacroTraffic,
    graph: &impl RoadGraph,
    hour: u8,
    dt_seconds: u32,
    ledger: &mut SupplyLedger,
) {
    if traffic.edges.is_empty() {
        return;
    }
    let mut i = 0;
    while i < traffic.dispatches.len() {
        let d = &mut traffic.dispatches[i];
        d.eta_seconds = d.eta_seconds.saturating_sub(dt_seconds);
        if d.eta_seconds == 0 {
            let done = traffic.dispatches.swap_remove(i);
            traffic.resolved_dispatches = traffic.resolved_dispatches.saturating_add(1);
            if let Some(e) = traffic.edges.get_mut(done.target_edge as usize) {
                e.blocked_vehicles = e.blocked_vehicles.saturating_sub(done.clears_blockage);
            }
            if done.clears_deficit > 0 {
                let cleared = done.clears_deficit.min(ledger.delayed_units);
                ledger.delayed_units -= cleared;
                ledger.depot_stock_units = ledger.depot_stock_units.saturating_add(cleared);
            }
        } else {
            i += 1;
        }
    }
    let total_s = u64::from(traffic.decay_remainder_s).saturating_add(u64::from(dt_seconds));
    let decay = (total_s / 1_800).min(255) as u8;
    traffic.decay_remainder_s = (total_s % 1_800) as u32;
    if decay > 0 {
        for e in &mut traffic.edges {
            e.decay_bad_hours(decay);
        }
    }
    for e in &mut traffic.edges {
        e.recompute();
    }
    if dt_seconds > 0 {
        const MAX_HOPS_PER_STEP: usize = 1_024;
        let n = traffic.edges.len();
        for d in &mut traffic.drivers {
            if !d.edge_progress_m.is_finite() || d.edge_progress_m < 0.0 {
                d.edge_progress_m = 0.0;
            }
            let mut remaining_s = f64::from(dt_seconds);
            let mut hops = 0usize;
            while remaining_s > 0.0 && hops < MAX_HOPS_PER_STEP {
                let cur = d.edge as usize;
                if cur >= n {
                    break;
                }
                let neighbors = graph.edge_neighbors(cur as u32);
                if neighbors.is_empty() {
                    break;
                }
                let edge_len_f32 = graph.edge_length_m(cur as u32);
                if !edge_len_f32.is_finite() || edge_len_f32 <= 0.0 {
                    break;
                }
                let speed = f64::from(
                    (traffic.edges[cur].current_speed_mps() * d.urgency_speed_scale()).max(0.1),
                );
                let edge_len = f64::from(edge_len_f32);
                let progress = f64::from(d.edge_progress_m);
                let dist_left = (edge_len - progress).max(0.0);
                let to_exit_s = dist_left / speed;
                if remaining_s < to_exit_s {
                    d.edge_progress_m = (progress + speed * remaining_s) as f32;
                    break;
                }
                remaining_s -= to_exit_s;
                let next = if traffic.edges[cur].congestion > 0.35
                    || traffic.edges[cur].hazard_at(hour) > 0.15
                {
                    let mut best = cur;
                    let mut best_cost = f32::INFINITY;
                    for &cand in neighbors {
                        let ci = cand as usize;
                        if ci >= n {
                            continue;
                        }
                        let e = &traffic.edges[ci];
                        let cost = graph.edge_length_m(cand) / e.current_speed_mps()
                            + e.hazard_at(hour) * 40.0;
                        if cost < best_cost {
                            best_cost = cost;
                            best = ci;
                        }
                    }
                    best
                } else {
                    let pick = (d.resident as usize)
                        .wrapping_add(cur)
                        .wrapping_add(usize::from(hour))
                        % neighbors.len();
                    let cand = neighbors[pick] as usize;
                    if cand < n { cand } else { cur }
                };
                if next != cur {
                    traffic.edges[cur].vehicles = traffic.edges[cur].vehicles.saturating_sub(1);
                    traffic.edges[next].vehicles = traffic.edges[next].vehicles.saturating_add(1);
                    d.edge = next as u32;
                    d.edge_progress_m = 0.0;
                } else {
                    d.edge_progress_m = edge_len_f32;
                    break;
                }
                hops += 1;
            }
        }
    }
    for e in &mut traffic.edges {
        e.recompute();
    }
}

fn make_directed_cycle(n: usize) -> SimpleRoadGraph {
    let edges = (0..n)
        .map(|i| SimpleEdge {
            length_m: 85.0 + ((i * 17) % 55) as f32,
            free_speed_mps: 11.3 + (i % 4) as f32 * 1.1,
            capacity: 20,
            town: (i % 2) as u16,
            neighbors: vec![((i + 1) % n) as u32],
        })
        .collect();
    SimpleRoadGraph::new(edges)
}

/// Builds a 5×5 node grid with 40 undirected road edges (20 horizontal + 20 vertical).
fn make_grid_5x5() -> SimpleRoadGraph {
    let mut endpoints = Vec::with_capacity(40);
    let mut node_edges: Vec<Vec<u32>> = vec![Vec::new(); 25];
    for y in 0..5usize {
        for x in 0..4usize {
            let u = y * 5 + x;
            let v = u + 1;
            let idx = endpoints.len() as u32;
            endpoints.push((u, v));
            node_edges[u].push(idx);
            node_edges[v].push(idx);
        }
    }
    for y in 0..4usize {
        for x in 0..5usize {
            let u = y * 5 + x;
            let v = u + 5;
            let idx = endpoints.len() as u32;
            endpoints.push((u, v));
            node_edges[u].push(idx);
            node_edges[v].push(idx);
        }
    }
    assert_eq!(endpoints.len(), 40);
    let edges = endpoints
        .iter()
        .enumerate()
        .map(|(i, &(u, v))| {
            let mut neighbors: Vec<u32> = node_edges[u]
                .iter()
                .chain(node_edges[v].iter())
                .copied()
                .filter(|&e| e != i as u32)
                .collect();
            neighbors.sort_unstable();
            neighbors.dedup();
            SimpleEdge {
                length_m: 95.0 + (i % 5) as f32 * 17.0,
                free_speed_mps: 11.7 + (i % 3) as f32 * 1.4,
                capacity: 24,
                town: (i % 4) as u16,
                neighbors,
            }
        })
        .collect();
    SimpleRoadGraph::new(edges)
}

fn make_disconnected_graph() -> SimpleRoadGraph {
    SimpleRoadGraph::new(vec![
        // Component A: 3-cycle
        SimpleEdge { length_m: 90.0, free_speed_mps: 12.3, capacity: 16, town: 0, neighbors: vec![1] },
        SimpleEdge { length_m: 115.0, free_speed_mps: 13.7, capacity: 16, town: 0, neighbors: vec![2] },
        SimpleEdge { length_m: 105.0, free_speed_mps: 11.1, capacity: 16, town: 0, neighbors: vec![0] },
        // Component B: 2-cycle
        SimpleEdge { length_m: 80.0, free_speed_mps: 14.3, capacity: 12, town: 1, neighbors: vec![4] },
        SimpleEdge { length_m: 130.0, free_speed_mps: 10.7, capacity: 12, town: 1, neighbors: vec![3] },
        // Component C: isolated edge (no neighbors)
        SimpleEdge { length_m: 100.0, free_speed_mps: 13.9, capacity: 10, town: 2, neighbors: vec![] },
        // Component D: self-loop edge (next == cur)
        SimpleEdge { length_m: 100.0, free_speed_mps: 13.9, capacity: 10, town: 2, neighbors: vec![6] },
        // Component E: out-of-bounds neighbor only (cand >= n -> stays on cur)
        SimpleEdge { length_m: 100.0, free_speed_mps: 13.9, capacity: 10, town: 3, neighbors: vec![99] },
    ])
}

fn make_straight_highway(n: usize) -> SimpleRoadGraph {
    let edges = (0..n)
        .map(|i| SimpleEdge {
            length_m: 110.0 + (i % 7) as f32 * 13.0,
            free_speed_mps: 18.5 + (i % 3) as f32 * 1.2,
            capacity: 30,
            town: (i % 3) as u16,
            neighbors: if i + 1 < n { vec![(i + 1) as u32] } else { Vec::new() },
        })
        .collect();
    SimpleRoadGraph::new(edges)
}

fn populate_drivers(traffic: &mut MacroTraffic, graph: &impl RoadGraph) {
    let n = graph.edge_count();
    let count = (n * 3).min(96);
    for r in 0..count {
        let edge = (r % n) as u32;
        let mut d = DriverState::from_resident(
            (r + 1) as u32,
            edge,
            0,
            (n - 1) as u32,
            if r % 9 == 0 { 0.4 } else { 0.0 },
            if r % 7 == 0 { 0.7 } else { 0.1 },
            r % 5 == 0,
            r % 13 == 0,
        );
        // Exercise fractional initial progress, > edge_len progress, negative & NaN sanitization.
        d.edge_progress_m = match r % 8 {
            1 => 17.25,
            2 => 63.7,
            3 => 250.0,
            4 => -4.5,
            5 => f32::NAN,
            _ => 0.0,
        };
        assert!(traffic.add_driver(d));
    }
}

fn assert_exact_parity(
    label: &str,
    graph: &impl RoadGraph,
    base: &MacroTraffic,
    hour: u8,
    dt: u32,
) {
    let mut fast = base.clone();
    let mut naive = base.clone();
    let mut ledger_fast = SupplyLedger::new(100_000, 50_000, 80_000, 500);
    let mut ledger_naive = ledger_fast;

    fast.step_edges(graph, hour, dt, &mut ledger_fast);
    naive_step_edges(&mut naive, graph, hour, dt, &mut ledger_naive);

    assert_eq!(ledger_fast, ledger_naive, "{label} dt={dt}: ledger mismatch");
    assert_eq!(
        fast.resolved_dispatches, naive.resolved_dispatches,
        "{label} dt={dt}: resolved_dispatches mismatch"
    );
    assert_eq!(
        fast.decay_remainder_s, naive.decay_remainder_s,
        "{label} dt={dt}: decay_remainder_s mismatch"
    );

    let mut edge_mismatches = 0usize;
    let mut max_prog_delta = 0.0_f32;
    for (idx, (df, dn)) in fast.drivers.iter().zip(&naive.drivers).enumerate() {
        if df.edge != dn.edge {
            edge_mismatches += 1;
        }
        assert_eq!(
            df.edge_progress_m.is_finite(),
            dn.edge_progress_m.is_finite(),
            "{label} dt={dt} driver[{idx}]: finiteness mismatch (fast={} naive={})",
            df.edge_progress_m,
            dn.edge_progress_m
        );
        assert!(
            df.edge_progress_m.is_finite() || dt == 0,
            "{label} dt={dt} driver[{idx}]: non-finite progress {}",
            df.edge_progress_m
        );
        if df.edge_progress_m.is_finite() {
            let delta = (df.edge_progress_m - dn.edge_progress_m).abs();
            max_prog_delta = max_prog_delta.max(delta);
            assert!(
                delta < 1e-3,
                "{label} dt={dt} driver[{idx}] edge={}/{}: progress delta {delta:.6} >= 1e-3 (fast={} naive={})",
                df.edge,
                dn.edge,
                df.edge_progress_m,
                dn.edge_progress_m
            );
        }
    }
    assert!(
        max_prog_delta < 1e-3,
        "{label} dt={dt}: max progress delta {max_prog_delta:.6} >= 1e-3"
    );
    assert_eq!(
        edge_mismatches, 0,
        "{label} dt={dt}: {edge_mismatches} driver edge mismatches"
    );
    for (ei, (ef, en)) in fast.edges.iter().zip(&naive.edges).enumerate() {
        assert_eq!(
            ef.vehicles, en.vehicles,
            "{label} dt={dt} edge[{ei}]: vehicle count mismatch (fast={} naive={})",
            ef.vehicles, en.vehicles
        );
        assert_eq!(
            ef.bad_hours, en.bad_hours,
            "{label} dt={dt} edge[{ei}]: bad_hours mismatch"
        );
        assert_eq!(
            ef.blocked_vehicles, en.blocked_vehicles,
            "{label} dt={dt} edge[{ei}]: blocked_vehicles mismatch"
        );
    }
}

#[test]
fn orbit_collapse_matches_naive_across_topologies() {
    let dts = [0_u32, 1, 60, 600, 3_600, 86_400];

    let ring16 = SimpleRoadGraph::ring(16, 2);
    let cycle4 = make_directed_cycle(4);
    let cycle8 = make_directed_cycle(8);
    let grid5 = make_grid_5x5();
    let disconnected = make_disconnected_graph();
    let highway30 = make_straight_highway(30);

    // 1. Standard topologies (ring, 4-cycle, 8-cycle, 5x5 grid, disconnected, acyclic 30-edge highway).
    let cases: [(&str, &SimpleRoadGraph); 6] = [
        ("ring16", &ring16),
        ("cycle4", &cycle4),
        ("cycle8", &cycle8),
        ("grid5x5", &grid5),
        ("disconnected", &disconnected),
        ("highway30", &highway30),
    ];
    for (name, graph) in cases {
        let mut base = MacroTraffic::from_graph(graph);
        populate_drivers(&mut base, graph);
        for &dt in &dts {
            assert_exact_parity(name, graph, &base, 8, dt);
        }
    }

    // 2. Congested detour + bad_hours hazard on both ring16 and 5x5 grid.
    for (name, graph) in [("congested_ring16", &ring16), ("congested_grid5x5", &grid5)] {
        let mut base = MacroTraffic::from_graph(graph);
        populate_drivers(&mut base, graph);
        let _ = base.apply_incident(
            HostIncident::Crash { edge: 4, driver: 1, severity_u8: 3 },
            8,
            None,
        );
        // Elevate hazard_at(8) > 0.15 on an uncongested edge as well.
        base.edges[9].record_bad_hour(8, 120);
        for &dt in &dts {
            assert_exact_parity(name, graph, &base, 8, dt);
        }
    }

    // 3. Uncounted 0-vehicle drivers (pushed directly onto edges with vehicles == 0),
    //    including TWO uncounted drivers sharing edge 0 so return-to-origin saturation is tested.
    for (name, graph) in [
        ("uncounted_ring16", &ring16),
        ("uncounted_cycle4", &cycle4),
        ("uncounted_disconnected", &disconnected),
    ] {
        let mut base = MacroTraffic::from_graph(graph);
        populate_drivers(&mut base, graph);
        base.edges[0].vehicles = 0;
        base.drivers.push(DriverState::from_resident(9_001, 0, 0, 1, 0.0, 0.0, false, false));
        base.drivers.push(DriverState::from_resident(9_002, 0, 0, 1, 0.0, 0.0, false, false));
        // Also add an OOB-edge driver to ensure exact early-continue handling.
        base.drivers.push(DriverState::from_resident(9_003, 9_999, 0, 0, 0.0, 0.0, false, false));
        for &dt in &dts {
            assert_exact_parity(name, graph, &base, 8, dt);
        }
    }

    // 4. Multi-hour chained trajectory (hour 8 -> 9 -> 10) carrying fractional progress across steps.
    let mut fast_chain = MacroTraffic::from_graph(&grid5);
    populate_drivers(&mut fast_chain, &grid5);
    let _ = fast_chain.apply_incident(
        HostIncident::Crash { edge: 12, driver: 3, severity_u8: 2 },
        8,
        None,
    );
    let mut naive_chain = fast_chain.clone();
    let mut l_fast = SupplyLedger::new(100_000, 50_000, 80_000, 500);
    let mut l_naive = l_fast;
    for h in 8..11u8 {
        fast_chain.step_edges(&grid5, h, 3_600, &mut l_fast);
        naive_step_edges(&mut naive_chain, &grid5, h, 3_600, &mut l_naive);
        for (i, (df, dn)) in fast_chain.drivers.iter().zip(&naive_chain.drivers).enumerate() {
            assert_eq!(df.edge, dn.edge, "multi-hour h={h} driver[{i}] edge mismatch");
            assert!(
                (df.edge_progress_m - dn.edge_progress_m).abs() < 1e-3,
                "multi-hour h={h} driver[{i}] progress drift: fast={} naive={}",
                df.edge_progress_m,
                dn.edge_progress_m
            );
        }
        for (ei, (ef, en)) in fast_chain.edges.iter().zip(&naive_chain.edges).enumerate() {
            assert_eq!(ef.vehicles, en.vehicles, "multi-hour h={h} edge[{ei}] vehicles mismatch");
        }
    }
}

#[test]
fn timestep_invariance_1s_60s_3600s_on_ring_and_grid() {
    let ring = SimpleRoadGraph::ring(16, 2);
    let grid = make_grid_5x5();

    for (name, graph) in [("ring16", &ring), ("grid5x5", &grid)] {
        for resident in [1_u32, 7, 13, 42] {
            let start_edge = resident % (graph.edge_count() as u32);
            let make = || {
                let mut t = MacroTraffic::from_graph(graph);
                assert!(t.add_driver(DriverState::from_resident(
                    resident, start_edge, 0, 8, 0.0, 0.0, false, false
                )));
                t.edges[4].bad_hours[(8 / 3) as usize] = 100;
                t
            };

            let mut coarse = make();
            let mut l_coarse = SupplyLedger::new(0, 0, 0, 0);
            coarse.step_edges(graph, 8, 3_600, &mut l_coarse);

            let mut min_step = make();
            let mut l_min = SupplyLedger::new(0, 0, 0, 0);
            for _ in 0..60 {
                min_step.step_edges(graph, 8, 60, &mut l_min);
            }

            let mut sec_step = make();
            let mut l_sec = SupplyLedger::new(0, 0, 0, 0);
            for _ in 0..3_600 {
                sec_step.step_edges(graph, 8, 1, &mut l_sec);
            }

            let bin = (8 / 3) as usize;
            assert_eq!(coarse.edges[4].bad_hours[bin], 98, "{name} r={resident}: 3600s decay");
            assert_eq!(min_step.edges[4].bad_hours[bin], 98, "{name} r={resident}: 60s decay");
            assert_eq!(sec_step.edges[4].bad_hours[bin], 98, "{name} r={resident}: 1s decay");

            let dc = coarse.drivers[0];
            let dm = min_step.drivers[0];
            let ds = sec_step.drivers[0];
            assert_eq!(
                dm.edge, dc.edge,
                "{name} r={resident}: 60x60s edge {} != 1x3600s edge {}",
                dm.edge, dc.edge
            );
            assert_eq!(
                ds.edge, dc.edge,
                "{name} r={resident}: 3600x1s edge {} != 1x3600s edge {}",
                ds.edge, dc.edge
            );
            assert!(
                (dm.edge_progress_m - dc.edge_progress_m).abs() < 0.1,
                "{name} r={resident}: 60x60s progress {} vs 1x3600s {}",
                dm.edge_progress_m,
                dc.edge_progress_m
            );
            assert!(
                (ds.edge_progress_m - dc.edge_progress_m).abs() < 0.2,
                "{name} r={resident}: 3600x1s progress {} vs 1x3600s {}",
                ds.edge_progress_m,
                dc.edge_progress_m
            );
        }
    }
}

#[test]
fn bench_10k_residents_1k_edges_speedup() {
    let graph = SimpleRoadGraph::ring(1_000, 10);
    let mut traffic = MacroTraffic::from_graph(&graph);
    let mut ledger = SupplyLedger::new(1_000_000, 500_000, 2_000_000, 10_000);
    for r in 0..10_000_u32 {
        assert!(traffic.add_driver(DriverState::from_resident(
            r,
            r % 1_000,
            r % 100,
            (r + 17) % 100,
            if r % 20 == 0 { 0.5 } else { 0.0 },
            0.15,
            r % 11 == 0,
            false,
        )));
    }

    // 2-hour warmup before the 24-hour timed window avoids cold OS page-fault spikes.
    for h in 0..2_u8 {
        traffic.step_edges(black_box(&graph), h, 3_600, &mut ledger);
    }

    let mut times_us = Vec::with_capacity(24);
    for h in 0..24_u8 {
        if h == 8 {
            let _ = traffic.apply_incident(
                HostIncident::Crash { edge: 420, driver: 20, severity_u8: 3 },
                h,
                None,
            );
        }
        let t0 = Instant::now();
        traffic.step_edges(black_box(&graph), h, 3_600, &mut ledger);
        times_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    black_box(&traffic);

    let total_vehicles: u32 = traffic.edges.iter().map(|e| e.vehicles).sum();
    assert_eq!(total_vehicles, 10_000, "vehicle conservation broken over 24h");
    assert_eq!(ledger.delta_cents(), 0);
    assert_eq!(traffic.resolved_dispatches, 3);
    assert!(traffic.drivers.iter().all(|d| d.edge < 1_000 && d.edge_progress_m.is_finite()));

    times_us.sort_by(f64::total_cmp);
    let p50 = times_us[times_us.len() / 2];
    let p99 = times_us[(times_us.len() * 99) / 100];
    println!(
        "MacroTraffic::step_edges 10k drivers x 1k edges (24h): p50={p50:.1}us p99={p99:.1}us"
    );
    if cfg!(not(debug_assertions)) {
        assert!(
            p99 < 1_500.0,
            "kill criterion breached: p99={p99:.1}us >= 1500.0us (baseline was 95.8ms)"
        );
    }
}
