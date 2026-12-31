// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Verification tests for multi-hop Dijkstra [`TrafficRouter`], congestion-routed
//! emergency dispatches with EMS trauma cooling, and hop-bucketed
//! `promote_nearest_with_scratch` bit-exact parity.

use foreplay_eris::society::traffic::{TrafficRouter, resolve_ems_trauma};
use foreplay_eris::society::{
    BodyBridge, DispatchKind, DriverState, HostIncident, MacroTraffic, RoadGraph, SimpleEdge,
    SimpleRoadGraph, SupplyLedger,
};
use std::collections::VecDeque;

/// Custom 2-corridor ladder [`RoadGraph`] with an isolated edge:
///
/// - Direct 2-hop corridor: `0 -> 1 (clear at hop 1) -> 2 (Fire trap!) -> 6`
/// - Intact 3-hop bypass:   `0 -> 3 -> 4 -> 5 -> 6`
/// - Isolated edge:         `7` (unreachable from `0`)
#[derive(Clone, Debug)]
struct LadderCorridorGraph {
    lengths: [f32; 8],
    speeds: [f32; 8],
    caps: [u32; 8],
    neighbors: [&'static [u32]; 8],
}

impl LadderCorridorGraph {
    fn new() -> Self {
        Self {
            lengths: [100.0, 100.0, 100.0, 110.0, 110.0, 110.0, 100.0, 100.0],
            speeds: [15.0, 15.0, 15.0, 14.0, 14.0, 14.0, 15.0, 15.0],
            caps: [20, 20, 20, 24, 24, 24, 20, 20],
            neighbors: [
                &[1, 3], // 0: start hub
                &[0, 2], // 1: direct corridor hop 1 (clear!)
                &[1, 6], // 2: direct corridor hop 2 (Fire blocks here)
                &[0, 4], // 3: bypass arterial hop 1
                &[3, 5], // 4: bypass arterial hop 2
                &[4, 6], // 5: bypass arterial hop 3
                &[2, 5], // 6: goal hub
                &[],     // 7: isolated edge
            ],
        }
    }
}

impl RoadGraph for LadderCorridorGraph {
    fn edge_count(&self) -> usize {
        self.lengths.len()
    }

    fn edge_length_m(&self, edge: u32) -> f32 {
        self.lengths.get(edge as usize).copied().unwrap_or(100.0)
    }

    fn edge_speed_mps(&self, edge: u32) -> f32 {
        self.speeds.get(edge as usize).copied().unwrap_or(13.9)
    }

    fn edge_capacity(&self, edge: u32) -> u32 {
        self.caps.get(edge as usize).copied().unwrap_or(1)
    }

    fn edge_town(&self, edge: u32) -> u16 {
        u16::from(edge >= 4)
    }

    fn edge_neighbors(&self, edge: u32) -> &[u32] {
        self.neighbors.get(edge as usize).copied().unwrap_or(&[])
    }
}

#[derive(Debug, Default)]
struct RecordingBridge {
    focus: Option<u32>,
    promoted: Vec<(u32, u32, u32, u8)>,
    dispatched: Vec<(DispatchKind, u32, u32)>,
}

impl BodyBridge for RecordingBridge {
    fn focus_edge(&self) -> Option<u32> {
        self.focus
    }

    fn on_promote_driver(&mut self, resident: u32, edge: u32, speed_mps: f32, alert_level: u8) {
        self.promoted.push((resident, edge, speed_mps.to_bits(), alert_level));
    }

    fn on_dispatch(&mut self, kind: DispatchKind, target_edge: u32, incident_id: u32) {
        self.dispatched.push((kind, target_edge, incident_id));
    }
}

/// Verbatim unoptimized reference oracle matching the original full-BFS + full-sort
/// `MacroTraffic::promote_nearest` ordering `(hop, resident, idx)`.
fn naive_promote_indices(
    traffic: &MacroTraffic,
    graph: &impl RoadGraph,
    focus: u32,
    cap: usize,
) -> Vec<usize> {
    let n = traffic.edges.len();
    if cap == 0 || n == 0 || (focus as usize) >= n {
        return Vec::new();
    }
    let mut dist = vec![u8::MAX; n];
    let mut q = VecDeque::new();
    dist[focus as usize] = 0;
    q.push_back(focus);
    while let Some(u) = q.pop_front() {
        let du = dist[u as usize];
        if du >= 6 {
            continue;
        }
        for &v in graph.edge_neighbors(u) {
            let vi = v as usize;
            if vi < n && dist[vi] == u8::MAX {
                dist[vi] = du + 1;
                q.push_back(v);
            }
        }
    }
    let mut ranked: Vec<(u8, u32, usize)> = traffic
        .drivers
        .iter()
        .enumerate()
        .filter_map(|(idx, d)| {
            let di = *dist.get(d.edge as usize)?;
            (di != u8::MAX).then_some((di, d.resident, idx))
        })
        .collect();
    ranked.sort_unstable();
    ranked.into_iter().take(cap).map(|(_, _, idx)| idx).collect()
}

fn make_corridor_5() -> SimpleRoadGraph {
    SimpleRoadGraph::new(vec![
        SimpleEdge { length_m: 150.0, free_speed_mps: 15.0, capacity: 8, town: 0, neighbors: vec![1] },
        SimpleEdge { length_m: 150.0, free_speed_mps: 15.0, capacity: 8, town: 0, neighbors: vec![0, 2] },
        SimpleEdge { length_m: 150.0, free_speed_mps: 15.0, capacity: 8, town: 0, neighbors: vec![1, 3] },
        SimpleEdge { length_m: 150.0, free_speed_mps: 15.0, capacity: 8, town: 0, neighbors: vec![2, 4] },
        SimpleEdge { length_m: 150.0, free_speed_mps: 15.0, capacity: 8, town: 0, neighbors: vec![3] },
    ])
}

/// 5×5 node grid (40 edges) + disconnected 8-edge ring (40..48) + isolated edge (48)
/// + self-loop/duplicate-neighbor edge (49) = 50 edges total.
fn make_parity_graph() -> SimpleRoadGraph {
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
    let mut edges: Vec<SimpleEdge> = endpoints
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
                length_m: 100.0 + (i % 5) as f32 * 15.0,
                free_speed_mps: 12.0 + (i % 3) as f32 * 1.5,
                capacity: 24,
                town: (i % 4) as u16,
                neighbors,
            }
        })
        .collect();

    // Disconnected 8-edge ring on edges 40..48.
    for i in 0..8u32 {
        let prev = 40 + ((i + 7) % 8);
        let next = 40 + ((i + 1) % 8);
        edges.push(SimpleEdge {
            length_m: 120.0,
            free_speed_mps: 13.9,
            capacity: 20,
            town: 4,
            neighbors: vec![prev, next],
        });
    }
    // Edge 48: isolated component.
    edges.push(SimpleEdge {
        length_m: 120.0,
        free_speed_mps: 13.9,
        capacity: 12,
        town: 5,
        neighbors: Vec::new(),
    });
    // Edge 49: self-loop + duplicate neighbor + OOB neighbor.
    edges.push(SimpleEdge {
        length_m: 120.0,
        free_speed_mps: 13.9,
        capacity: 12,
        town: 5,
        neighbors: vec![49, 49, 999],
    });
    assert_eq!(edges.len(), 50);
    SimpleRoadGraph::new(edges)
}

#[test]
fn multihop_fire_trap_steers_commuters_onto_bypass_arterial() {
    let graph = LadderCorridorGraph::new();
    let mut traffic = MacroTraffic::from_graph(&graph);
    let mut ledger = SupplyLedger::new(100_000, 50_000, 80_000, 500);
    let mut router = TrafficRouter::new();
    let mut path = Vec::new();

    // Baseline clear network: shortest route uses direct 2-hop corridor 0 -> 1 -> 2 -> 6.
    let clear_s = router
        .route_shortest_path(&graph, &traffic, 0, 6, 8, &mut path)
        .expect("clear route exists");
    assert_eq!(path, vec![0, 1, 2, 6]);
    assert!((clear_s - 20.0).abs() < 1e-2, "expected ~20.0s, got {clear_s}");
    assert_eq!(router.next_hop_to(&graph, &traffic, 0, 6, 8), Some(1));

    // Identity, unreachable, and OOB rejections.
    assert_eq!(router.route_shortest_path(&graph, &traffic, 0, 0, 8, &mut path), Some(0.0));
    assert_eq!(path, vec![0]);
    assert_eq!(router.next_hop_to(&graph, &traffic, 0, 0, 8), Some(0));
    assert!(router.route_shortest_path(&graph, &traffic, 0, 7, 8, &mut path).is_none());
    assert!(path.is_empty());
    assert_eq!(router.next_hop_to(&graph, &traffic, 0, 7, 8), None);
    assert!(router.route_shortest_path(&graph, &traffic, 99, 6, 8, &mut path).is_none());
    assert!(router.route_shortest_path(&graph, &traffic, 0, 99, 8, &mut path).is_none());

    // Ignite Fire at hop 2 (edge 2); hop 1 (edge 1) stays completely clear & uncongested!
    traffic
        .apply_incident(HostIncident::Fire { edge: 2, severity_u8: 3 }, 8, None)
        .expect("valid fire edge");
    assert_eq!(traffic.edges[1].blocked_vehicles, 0);
    assert_eq!(traffic.edges[1].congestion, 0.0);
    assert!(traffic.edges[2].blocked_vehicles > 0);

    // Multi-hop Dijkstra sees past the clear hop-1 trap and routes onto bypass 0 -> 3 -> 4 -> 5 -> 6.
    let bypass_s = router
        .route_shortest_path(&graph, &traffic, 0, 6, 8, &mut path)
        .expect("bypass route exists");
    assert_eq!(path, vec![0, 3, 4, 5, 6]);
    let expected_bypass = 3.0 * (110.0 / 14.0) + (100.0 / 15.0);
    assert!(
        (bypass_s - expected_bypass).abs() < 1e-2,
        "expected ~{expected_bypass:.2}s, got {bypass_s}"
    );
    assert_eq!(router.next_hop_to(&graph, &traffic, 0, 6, 8), Some(3));

    // Add 8 commuters on edge 0 bound for edge 6.
    for r in 1..=8u32 {
        assert!(traffic.add_driver(DriverState::from_resident(r, 0, 0, 6, 0.0, 0.0, false, false)));
    }

    // Step 10s: every commuter leaves edge 0 and enters bypass edge 3 (zero enter trap edge 1 or 2).
    router.step_edges_routed(&mut traffic, &graph, 8, 10, &mut ledger);
    assert_eq!(traffic.edges[1].vehicles, 0, "no commuter may walk into hop-1 fire trap");
    assert_eq!(traffic.edges[2].vehicles, 0, "no commuter may enter burning edge 2");
    assert_eq!(traffic.edges[3].vehicles, 8, "all 8 commuters must steer onto bypass arterial");
    assert!(traffic.drivers.iter().all(|d| d.edge == 3));

    // Step 28s more (fire still active since FireDept ETA = 160s): all commuters reach goal 6
    // via bypass and reverse their commute (origin_place=6, dest_place=0).
    router.step_edges_routed(&mut traffic, &graph, 8, 28, &mut ledger);
    assert_eq!(traffic.edges[1].vehicles, 0);
    assert_eq!(traffic.edges[2].vehicles, 0);
    assert!(
        traffic.drivers.iter().all(|d| d.origin_place == 6 && d.dest_place == 0),
        "all commuters must reverse origin/dest on arrival at edge 6"
    );
    let total_vehicles: u32 = traffic.edges.iter().map(|e| e.vehicles).sum();
    assert_eq!(total_vehicles, 8, "vehicle conservation broken");
    assert_eq!(ledger.delta_cents(), 0);

    // Emergency fallback: if BOTH corridors are blocked (Fire on bypass edge 4 too),
    // route_shortest_path still returns a finite emergency fallback path instead of None.
    let mut blocked_all = traffic.clone();
    blocked_all
        .apply_incident(HostIncident::Fire { edge: 4, severity_u8: 3 }, 8, None)
        .expect("valid bypass fire edge");
    let fallback_s = router
        .route_shortest_path(&graph, &blocked_all, 0, 6, 8, &mut path)
        .expect("emergency fallback route must succeed when all paths are blocked");
    assert_eq!(path.first().copied(), Some(0));
    assert_eq!(path.last().copied(), Some(6));
    assert!(fallback_s.is_finite() && fallback_s > bypass_s);
}

#[test]
fn congestion_routed_dispatch_ems_cooling_and_zero_sum_ledger() {
    let graph = make_corridor_5();
    let mut router = TrafficRouter::new();
    let hour = 8u8;
    let bin = ((hour % 24) / 3) as usize;

    // Measure routed Tow & Ems ETAs across progressively heavier approach congestion.
    let approach_loads = [0u32, 10, 20, 48];
    let mut ems_etas = Vec::with_capacity(approach_loads.len());
    let mut tow_etas = Vec::with_capacity(approach_loads.len());
    let mut free_flow_traffic: Option<MacroTraffic> = None;
    let mut gridlocked_traffic: Option<MacroTraffic> = None;

    for &per_edge_vehicles in &approach_loads {
        let mut traffic = MacroTraffic::from_graph(&graph);
        let mut next_res = 1u32;
        for edge in 1..=3u32 {
            for _ in 0..per_edge_vehicles {
                assert!(traffic.add_driver(DriverState::from_resident(
                    next_res, edge, 0, 4, 0.0, 0.0, false, false,
                )));
                next_res += 1;
            }
        }
        let mut bridge = RecordingBridge::default();
        let (inc_id, routed_s) = router
            .dispatch_incident_routed(
                &mut traffic,
                &graph,
                HostIncident::Crash { edge: 4, driver: 1, severity_u8: 3 },
                hour,
                0,
                Some(&mut bridge),
            )
            .expect("valid incident edge");
        assert_eq!(inc_id, 1);
        assert!(routed_s.is_some_and(|s| s > 0));
        assert_eq!(bridge.dispatched.len(), 3);

        let ems = traffic
            .dispatches
            .iter()
            .find(|d| d.kind == DispatchKind::Ems)
            .expect("EMS dispatched")
            .eta_seconds;
        let tow = traffic
            .dispatches
            .iter()
            .find(|d| d.kind == DispatchKind::Tow)
            .expect("Tow dispatched")
            .eta_seconds;
        ems_etas.push(ems);
        tow_etas.push(tow);

        if per_edge_vehicles == 0 {
            free_flow_traffic = Some(traffic);
        } else if per_edge_vehicles == 48 {
            gridlocked_traffic = Some(traffic);
        }
    }

    // Monotonicity across every congestion step + >= 2x free-flow ETA under gridlock.
    for w in ems_etas.windows(2) {
        assert!(w[1] > w[0], "EMS ETA must increase monotonically with approach load: {ems_etas:?}");
    }
    for w in tow_etas.windows(2) {
        assert!(w[1] > w[0], "Tow ETA must increase monotonically with approach load: {tow_etas:?}");
    }
    assert!(
        *ems_etas.last().unwrap() >= ems_etas[0] * 2,
        "gridlocked EMS ETA ({}) must be >= 2x free-flow ({})",
        ems_etas.last().unwrap(),
        ems_etas[0]
    );
    assert!(
        *tow_etas.last().unwrap() >= tow_etas[0] * 2,
        "gridlocked Tow ETA ({}) must be >= 2x free-flow ({})",
        tow_etas.last().unwrap(),
        tow_etas[0]
    );

    // EMS arrival in `step_edges_routed` actively cools `bad_hours` trauma (unlike `step_edges`).
    let mut routed_ems = free_flow_traffic.expect("free-flow state saved");
    let mut baseline_ems = routed_ems.clone();
    let ems_eta = ems_etas[0];
    assert!(ems_eta < 1_800, "sub-1800s step isolates EMS cooling from passive decay");
    let bad_before = routed_ems.edges[4].bad_hours[bin];
    assert_eq!(bad_before, 72);

    let mut ledger = SupplyLedger::new(200_000, 75_000, 125_000, 400);
    let mut ledger_base = ledger;
    router.step_edges_routed(&mut routed_ems, &graph, hour, ems_eta, &mut ledger);
    baseline_ems.step_edges(&graph, hour, ems_eta, &mut ledger_base);

    assert_eq!(baseline_ems.edges[4].bad_hours[bin], bad_before, "passive decay is 0 under 1800s");
    assert!(
        routed_ems.edges[4].bad_hours[bin] < bad_before,
        "EMS arrival must cool target edge bad_hours: before={bad_before} after={}",
        routed_ems.edges[4].bad_hours[bin]
    );

    // Direct `resolve_ems_trauma` cools further and safely ignores OOB edges.
    let after_arrival = routed_ems.edges[4].bad_hours[bin];
    resolve_ems_trauma(&mut routed_ems, 4, hour);
    assert!(routed_ems.edges[4].bad_hours[bin] < after_arrival);
    TrafficRouter::resolve_ems_trauma(&mut routed_ems, 999, hour);

    // Gridlocked commuters trigger `late_shift_events`, freight clears stock, and ledger stays zero-sum.
    let mut grid = gridlocked_traffic.expect("gridlocked state saved");
    let late_before = grid.late_shift_events;
    let take = 35u32;
    ledger.depot_stock_units -= take;
    ledger.delayed_units += take;
    assert!(ledger.pay_household_to_merchant(2_500));
    assert!(ledger.pay_treasury_to_merchant(1_250));
    let (_, freight_routed) = router
        .dispatch_incident_routed(
            &mut grid,
            &graph,
            HostIncident::SupplyShortage { town: 0, depot_edge: 4, deficit_units: take },
            hour,
            0,
            None,
        )
        .expect("valid shortage edge");
    assert!(freight_routed.is_some());

    router.step_edges_routed(&mut grid, &graph, hour, 1_200, &mut ledger);
    assert!(
        grid.late_shift_events > late_before,
        "congested commuters must record late_shift_events"
    );
    assert_eq!(grid.dispatches.len(), 0);
    assert_eq!(grid.edges[4].blocked_vehicles, 0);
    assert_eq!(ledger.delayed_units, 0);
    assert_eq!(ledger.depot_stock_units, 400);
    assert_eq!(ledger.delta_cents(), 0);

    // OOB target returns None; OOB station returns Some((id, None)) keeping default ETAs.
    assert!(
        router
            .dispatch_incident_routed(
                &mut grid,
                &graph,
                HostIncident::RoadBlock { edge: 999, severity_u8: 1 },
                hour,
                0,
                None,
            )
            .is_none()
    );
    let (_, oob_station) = router
        .dispatch_incident_routed(
            &mut grid,
            &graph,
            HostIncident::RoadBlock { edge: 2, severity_u8: 1 },
            hour,
            999,
            None,
        )
        .expect("valid target edge with OOB station");
    assert_eq!(oob_station, None);
    assert_eq!(grid.dispatches.last().map(|d| d.eta_seconds), Some(240));
}

#[test]
fn promote_nearest_with_scratch_bit_exact_parity_oracle() {
    let graph = make_parity_graph();
    let mut traffic = MacroTraffic::from_graph(&graph);

    // 1,200 resident drivers across all 50 edges including intentional duplicate resident IDs
    // (to verify exact `(hop, resident, idx)` tie-breaking) and mixed urgency/risk profiles.
    for i in 0..1_200u32 {
        let edge = (i * 7 + i / 50) % 50;
        let resident = if i % 17 == 0 {
            // Force exact resident-ID ties across different driver indices.
            (i / 17) % 10
        } else {
            1_000 + ((i.wrapping_mul(2_654_435_761)) % 50_000)
        };
        let d = DriverState::from_resident(
            resident,
            edge,
            edge,
            (edge + 13) % 50,
            if i % 11 == 0 { 0.6 } else { 0.0 },
            if i % 13 == 0 { 0.8 } else { 0.1 },
            i % 5 == 0,
            i % 29 == 0,
        );
        assert!(traffic.add_driver(d));
    }
    // Add an OOB-edge driver directly and skew one edge's `vehicles` counter to ensure
    // early-exit BFS counts real drivers rather than trusting stale macro counts.
    traffic.drivers.push(DriverState::from_resident(77, 999, 0, 0, 0.0, 0.0, false, false));
    traffic.edges[0].vehicles = 500;

    let focus_edges = [0u32, 12, 24, 39, 40, 44, 48, 49, 50, 999];
    let caps = [0usize, 1, 2, 5, 16, 64, 250, 1_200, 5_000, usize::MAX];

    let mut router = TrafficRouter::new();
    let mut out = Vec::new();

    for &focus in &focus_edges {
        for &cap in &caps {
            // Seed `out` with junk before every call to prove it is always cleared cleanly.
            out.clear();
            out.push(usize::MAX);

            let expected = naive_promote_indices(&traffic, &graph, focus, cap);
            router.promote_nearest_with_scratch(&traffic, &graph, focus, cap, &mut out);
            assert_eq!(
                out, expected,
                "promote_nearest_with_scratch mismatch for focus={focus} cap={cap}"
            );

            let mut bridge = RecordingBridge { focus: Some(focus), ..RecordingBridge::default() };
            let count = traffic.promote_nearest(&graph, &mut bridge, cap);
            assert_eq!(
                count,
                expected.len(),
                "MacroTraffic::promote_nearest count mismatch for focus={focus} cap={cap}"
            );
            let expected_bridge: Vec<(u32, u32, u32, u8)> = expected
                .iter()
                .map(|&idx| {
                    let d = &traffic.drivers[idx];
                    let speed =
                        traffic.edges[d.edge as usize].current_speed_mps() * d.urgency_speed_scale();
                    let alert = (d.risk_score() * 255.0).round() as u8;
                    (d.resident, d.edge, speed.to_bits(), alert)
                })
                .collect();
            assert_eq!(
                bridge.promoted, expected_bridge,
                "MacroTraffic::promote_nearest payload/order mismatch for focus={focus} cap={cap}"
            );
        }
    }
}
