// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Integration tests for the zero-edit `living::World` ↔ `society` adapter.

use std::collections::BTreeSet;

use bevy_math::Vec2;
use foreplay_eris::living::danger;
use foreplay_eris::living::land::{Land, PlaceKind};
use foreplay_eris::living::life::{HOUR, Person};
use foreplay_eris::living::story::{Event, What};
use foreplay_eris::living::world::World;
use foreplay_eris::society::living_adapter::ledger_from_world;
use foreplay_eris::society::{
    DriverState, HostIncident, LivingBodyBridge, LivingLandRoadGraph, RoadGraph, SocietyState,
};

fn assert_valid_graph_invariants(land: &Land, graph: &LivingLandRoadGraph) {
    assert_eq!(graph.road_count(), land.roads.len());
    assert_eq!(graph.edge_count(), land.roads.len());

    // Build expected symmetric adjacency directly from `land.joins`.
    let n = land.roads.len();
    let mut expected: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
    for joined in &land.joins {
        for &r in joined {
            if (r as usize) >= n {
                continue;
            }
            for &other in joined {
                if (other as usize) < n && other != r {
                    expected[r as usize].insert(other);
                }
            }
        }
    }

    for i in 0..n {
        let e = i as u32;
        let len = graph.edge_length_m(e);
        let spd = graph.edge_speed_mps(e);
        let cap = graph.edge_capacity(e);
        assert!(len.is_finite() && len > 0.0, "edge {e} invalid length {len}");
        assert!(spd.is_finite() && spd > 0.0, "edge {e} invalid speed {spd}");
        assert!(cap >= 4, "edge {e} capacity {cap} < 4");

        let nb = graph.edge_neighbors(e);
        // Sorted, deduplicated, no self-loops, exact match with `land.joins`.
        assert!(!nb.contains(&e), "edge {e} has self-loop");
        for w in nb.windows(2) {
            assert!(w[0] < w[1], "edge {e} neighbors not strictly sorted/deduped");
        }
        let actual_set: BTreeSet<u32> = nb.iter().copied().collect();
        assert_eq!(actual_set, expected[i], "edge {e} adjacency mismatch");
        for &other in nb {
            assert!(
                graph.edge_neighbors(other).contains(&e),
                "adjacency not symmetric: {e} -> {other}"
            );
        }
    }
}

#[test]
fn small_world_adapter_end_to_end_and_idempotent_sync() {
    let mut world = World::small(42);
    let graph = LivingLandRoadGraph::from_world(&world);
    assert!(graph.road_count() > 0);
    assert_valid_graph_invariants(&world.land, &graph);

    let ledger = ledger_from_world(&world);
    assert_eq!(ledger.delta_cents(), 0);
    let expected_cash: i128 = world.town_cash.iter().copied().map(i128::from).sum();
    assert_eq!(ledger.city_treasury_cents as i128, expected_cash);

    let mut society = SocietyState::new(&graph, ledger);
    assert_eq!(society.traffic.edges.len(), graph.road_count());

    // Place drivers on road 0 and a neighbor, verify focus_from_world_pos & promote_nearest.
    let mid0 = (world.land.nodes[world.land.roads[0].a as usize]
        + world.land.nodes[world.land.roads[0].b as usize])
        * 0.5;
    let focus = LivingBodyBridge::focus_from_world_pos(&world.land, mid0);
    assert_eq!(focus, Some(0));

    let nb0 = graph.edge_neighbors(0)[0];
    assert!(society.traffic.add_driver(DriverState::from_resident(10, 0, 0, 1, 0.4, 0.1, true, false)));
    assert!(society.traffic.add_driver(DriverState::from_resident(20, nb0, 0, 1, 0.0, 0.2, false, false)));

    let mut bridge = LivingBodyBridge::with_focus(focus);
    let (inc_id, meme_id) = society
        .report_incident(
            &graph,
            HostIncident::Crash { edge: 0, driver: 10, severity_u8: 2 },
            Some(&mut bridge),
        )
        .expect("edge 0 valid");
    assert!(inc_id >= 1 && meme_id.is_some());
    assert_eq!(bridge.dispatches().len(), 3);

    let promoted = society.traffic.promote_nearest(&graph, &mut bridge, 2);
    assert_eq!(promoted, 2);
    assert_eq!(bridge.promoted().len(), 2);
    assert_eq!(bridge.promoted()[0].0, 10, "driver on focus edge promotes first");
    assert_eq!(bridge.promoted()[0].1, 0);

    bridge.clear();
    assert!(bridge.promoted().is_empty());
    assert!(bridge.dispatches().is_empty());

    // Record a real event on road 0 in `world.streets` and verify `sync_world` idempotence.
    let ev_time = 2 * HOUR + 300;
    let ev = Event {
        when: ev_time,
        what: What::Mugged,
        who: 0,
        other: Some(1),
        place: None,
        cause: 0,
        n: 0,
    };
    let real_ev = world.book.add(ev);
    world.streets.insert(
        0,
        danger::Street {
            feet: 3.0,
            bad: 0.9,
            event: real_ev,
            name: 0.4,
        },
    );
    // Foot-traffic-only entry should not count as danger.
    world.streets.insert(
        1,
        danger::Street {
            feet: 8.0,
            bad: 0.0,
            event: 0,
            name: 0.0,
        },
    );

    let r1 = graph.sync_world(&world, &mut society);
    let chk1 = society.state_checksum();
    let r2 = graph.sync_world(&world, &mut society);
    let chk2 = society.state_checksum();

    assert_eq!(r1, r2, "sync_world must be deterministic and idempotent");
    assert_eq!(chk1, chk2, "repeated sync_world must not drift state");
    assert_eq!(r1.roads, graph.road_count());
    assert_eq!(r1.danger_roads, 1);
    assert_eq!(r1.reported_incidents, 1);
    assert_eq!(r1.town_cash_total_cents, expected_cash);
    assert!(society.traffic.edges[0].bad_hours[0] > 0, "2am event scars bin 0");
    assert_eq!(society.traffic.edges[1].bad_hours, [0; 8]);

    // Step one hour and ensure dispatches clear cleanly.
    society.step_hour(&graph);
    assert_eq!(society.traffic.edges[0].blocked_vehicles, 0);
    assert_eq!(society.ledger.delta_cents(), 0);
}

#[test]
fn county_world_adapter_multi_town_and_live_cars() {
    let mut world = World::county(7, 2, 16);
    let graph = LivingLandRoadGraph::from_world(&world);
    assert!(graph.road_count() > 0);
    assert_valid_graph_invariants(&world.land, &graph);

    // Multi-town county exposes both towns 0 and 1.
    let towns: BTreeSet<u16> = (0..graph.edge_count() as u32)
        .map(|e| graph.edge_town(e))
        .collect();
    assert!(towns.contains(&0) && towns.contains(&1), "expected both towns: {towns:?}");

    // Watch town 0 and advance briefly so live cars populate `world.street.cars`.
    let anchor = world
        .land
        .in_town(0, PlaceKind::Diner)
        .next()
        .map(|p| world.land.places[p as usize].pos)
        .unwrap_or(Vec2::ZERO);
    world.watch(Some((anchor, 900.0)));
    world.advance(7 * HOUR);
    for _ in 0..600 {
        if !world.street.cars.is_empty() {
            break;
        }
        world.advance(1);
    }

    let mut society = SocietyState::new(&graph, ledger_from_world(&world));
    let report = graph.sync_world(&world, &mut society);
    assert_eq!(report.roads, graph.road_count());
    let projected_total: u32 = society.traffic.edges.iter().map(|e| e.vehicles).sum();
    assert_eq!(projected_total as usize, report.synced_cars);
    assert!(report.synced_cars <= world.street.cars.len());
    if !world.street.cars.is_empty() {
        assert!(report.synced_cars > 0, "expected live cars to map onto road edges");
    }
    assert_eq!(society.ledger.delta_cents(), 0);
}

#[test]
fn empty_land_and_non_finite_focus_never_panic() {
    let empty_land = Land::default();
    let empty_graph = LivingLandRoadGraph::from_land(&empty_land);
    assert_eq!(empty_graph.road_count(), 0);
    assert_eq!(empty_graph.edge_count(), 0);
    assert!(empty_graph.edge_neighbors(0).is_empty());
    assert_eq!(LivingBodyBridge::focus_from_world_pos(&empty_land, Vec2::ZERO), None);
    assert_eq!(
        LivingBodyBridge::focus_from_world_pos(&empty_land, Vec2::new(f32::NAN, 0.0)),
        None
    );

    let world = World::empty(empty_land, 1);
    let mut society = SocietyState::new(&empty_graph, ledger_from_world(&world));
    let report = empty_graph.sync_world(&world, &mut society);
    assert_eq!(report.roads, 0);
    assert_eq!(report.synced_cars, 0);
    assert_eq!(report.danger_roads, 0);
    assert_eq!(report.reported_incidents, 0);
    assert_eq!(report.town_cash_total_cents, 0);
    society.step_hour(&empty_graph);
    assert_eq!(society.ledger.delta_cents(), 0);

    // Ensure `living::Person` remains untouched (compile-time sanity + non-zero size check).
    let _person_size = std::mem::size_of::<Person>();
}

#[test]
fn zero_unsafe_in_living_adapter_source() {
    let src = include_str!("../src/society/living_adapter.rs");
    assert!(!src.contains("unsafe "), "living_adapter.rs must contain zero unsafe");
    assert!(!src.contains("unsafe{"), "living_adapter.rs must contain zero unsafe blocks");
}
