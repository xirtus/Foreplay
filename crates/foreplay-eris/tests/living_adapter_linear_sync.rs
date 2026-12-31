// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Linear `O(C)` live car sync verification, crowded-street benchmark vs the
//! legacy `O(C^2)` `Street::place_of` + nearest-road scan, and amortized `O(1)`
//! `LivingLandRoadGraph::nearest_road` parity tests.

use std::hint::black_box;
use std::time::Instant;

use bevy_math::Vec2;
use foreplay_eris::living::land::{Land, PlaceKind};
use foreplay_eris::living::life::{HOUR, MINUTE};
use foreplay_eris::living::world::World;
use foreplay_eris::society::living_adapter::ledger_from_world;
use foreplay_eris::society::{
    LivingBodyBridge, LivingLandRoadGraph, LivingSyncReport, SocietyState,
};

fn spawn_county_with_live_cars() -> World {
    let mut world = World::small(7);
    let anchor = world
        .land
        .in_town(0, PlaceKind::Bar)
        .next()
        .and_then(|p| world.land.places.get(p as usize))
        .map_or(Vec2::ZERO, |p| p.pos);
    world.watch(Some((anchor, 700.0)));
    world.advance(7 * HOUR);
    for _ in 0..(1_800 + 30 * MINUTE) {
        world.advance(1);
        if !world.street.cars.is_empty() {
            break;
        }
    }
    assert!(
        !world.street.cars.is_empty(),
        "expected World::small(7) with watched street to produce live cars"
    );
    world
}

fn legacy_quadratic_sync(world: &World, society: &mut SocietyState) -> usize {
    for edge in &mut society.traffic.edges {
        edge.vehicles = 0;
    }
    let mut synced = 0usize;
    for car in &world.street.cars {
        let Some((pos, _)) = world.street.place_of(car.id, &world.land) else {
            continue;
        };
        let Some(road_edge) = LivingBodyBridge::focus_from_world_pos(&world.land, pos) else {
            continue;
        };
        if let Some(edge) = society.traffic.edges.get_mut(road_edge as usize) {
            edge.vehicles = edge.vehicles.saturating_add(1);
            synced += 1;
        }
    }
    for edge in &mut society.traffic.edges {
        edge.recompute();
    }
    synced
}

fn assert_nearest_road_matches(land: &Land, graph: &LivingLandRoadGraph) {
    assert!(!land.nodes.is_empty(), "expected non-empty land nodes");
    let (mut min_x, mut min_y) = (f32::INFINITY, f32::INFINITY);
    let (mut max_x, mut max_y) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &node in &land.nodes {
        min_x = min_x.min(node.x);
        min_y = min_y.min(node.y);
        max_x = max_x.max(node.x);
        max_y = max_y.max(node.y);
    }
    let x0 = min_x - 300.0;
    let x1 = max_x + 300.0;
    let y0 = min_y - 300.0;
    let y1 = max_y + 300.0;

    let mut checked = 0usize;
    for iy in 0..4usize {
        let ty = iy as f32 / 3.0;
        let y = y0 + (y1 - y0) * ty;
        for ix in 0..8usize {
            let tx = ix as f32 / 7.0;
            let x = x0 + (x1 - x0) * tx;
            let pos = Vec2::new(x, y);
            let fast = graph.nearest_road(land, pos);
            let reference = LivingBodyBridge::focus_from_world_pos(land, pos);
            assert_eq!(fast, reference, "nearest_road mismatch at {pos:?}");
            assert!(fast.is_some(), "expected nearest road for finite query {pos:?}");
            checked += 1;
        }
    }
    assert_eq!(checked, 32);

    // Exact-tie checks directly on road junctions.
    let node_count = land.nodes.len();
    for idx in [0, node_count / 3, (2 * node_count) / 3, node_count - 1] {
        let pos = land.nodes[idx];
        assert_eq!(
            graph.nearest_road(land, pos),
            LivingBodyBridge::focus_from_world_pos(land, pos),
            "nearest_road junction tie mismatch at node {idx} ({pos:?})"
        );
    }

    // Non-finite coordinates must return None identically.
    for bad in [
        Vec2::new(f32::NAN, 0.0),
        Vec2::new(0.0, f32::NAN),
        Vec2::new(f32::NAN, f32::NAN),
        Vec2::new(f32::INFINITY, 10.0),
        Vec2::new(-10.0, f32::NEG_INFINITY),
    ] {
        assert_eq!(graph.nearest_road(land, bad), None);
        assert_eq!(LivingBodyBridge::focus_from_world_pos(land, bad), None);
    }
}

#[test]
fn iter_car_roads_matches_place_of_on_live_county() {
    let world = spawn_county_with_live_cars();
    let graph = LivingLandRoadGraph::from_world(&world);
    let mut society = SocietyState::new(&graph, ledger_from_world(&world));

    let car_roads: Vec<(u32, u32)> = world.street.iter_car_roads().collect();
    assert!(!car_roads.is_empty(), "expected live cars in iter_car_roads");
    assert_eq!(
        car_roads.len(),
        world.street.cars.len(),
        "every active watched car should expose a valid current_road"
    );

    let mut expected_vehicles = vec![0u32; world.land.roads.len()];
    for (car, &(id, road)) in world.street.cars.iter().zip(&car_roads) {
        assert_eq!(id, car.id);
        assert_eq!(car.current_road(), Some(road));
        assert!(
            (road as usize) < world.land.roads.len(),
            "road edge {road} out of bounds (roads={})",
            world.land.roads.len()
        );
        let Some((pos, heading)) = world.street.place_of(id, &world.land) else {
            panic!("place_of returned None for live car {id}");
        };
        assert!(
            pos.x.is_finite() && pos.y.is_finite() && heading.x.is_finite() && heading.y.is_finite(),
            "non-finite place_of output for live car {id}: pos={pos:?} heading={heading:?}"
        );
        expected_vehicles[road as usize] = expected_vehicles[road as usize].saturating_add(1);
    }

    let r1 = graph.sync_world(&world, &mut society);
    let chk1 = society.state_checksum();
    assert_eq!(r1.roads, world.land.roads.len());
    assert_eq!(r1.synced_cars, world.street.iter_car_roads().count());
    for (edge_idx, (&expected, edge)) in expected_vehicles
        .iter()
        .zip(&society.traffic.edges)
        .enumerate()
    {
        assert_eq!(
            edge.vehicles, expected,
            "vehicle count mismatch on road edge {edge_idx}"
        );
    }

    let r2 = graph.sync_world(&world, &mut society);
    let chk2 = society.state_checksum();
    assert_eq!(r1, r2, "sync_world report must be idempotent");
    assert_eq!(chk1, chk2, "sync_world state checksum must be idempotent");
}

#[test]
fn linear_sync_beats_quadratic_place_of_on_crowded_street() {
    const CROWDED_CARS: usize = 1_500;

    let mut world = spawn_county_with_live_cars();
    let templates = world.street.cars.clone();
    assert!(!templates.is_empty(), "need live car template(s)");

    world.street.cars.clear();
    world.street.cars.reserve(CROWDED_CARS);
    for i in 0..CROWDED_CARS {
        let mut car = templates[i % templates.len()].clone();
        car.id = (i as u32).saturating_add(1);
        world.street.cars.push(car);
    }
    assert_eq!(world.street.cars.len(), CROWDED_CARS);
    assert_eq!(world.street.iter_car_roads().count(), CROWDED_CARS);

    let graph = LivingLandRoadGraph::from_world(&world);
    let mut society = SocietyState::new(&graph, ledger_from_world(&world));
    let mut legacy_society = society.clone();

    // Warm up both paths once.
    let warmup_linear = graph.sync_world(&world, &mut society);
    assert_eq!(warmup_linear.synced_cars, CROWDED_CARS);
    let warmup_legacy = legacy_quadratic_sync(&world, &mut legacy_society);
    assert_eq!(warmup_legacy, CROWDED_CARS);

    let linear_batch: usize = if cfg!(not(debug_assertions)) { 40 } else { 4 };
    let legacy_batch: usize = if cfg!(not(debug_assertions)) { 2 } else { 1 };

    let mut linear_samples = [0.0_f64; 5];
    let mut last_report = LivingSyncReport::default();
    for sample in &mut linear_samples {
        let t0 = Instant::now();
        for _ in 0..linear_batch {
            last_report = graph.sync_world(black_box(&world), black_box(&mut society));
        }
        *sample = t0.elapsed().as_secs_f64() * 1e6 / linear_batch as f64;
    }
    black_box(last_report);
    linear_samples.sort_by(f64::total_cmp);
    let sync_us = linear_samples[linear_samples.len() / 2];

    let mut legacy_samples = [0.0_f64; 3];
    let mut legacy_synced = 0usize;
    for sample in &mut legacy_samples {
        let t0 = Instant::now();
        for _ in 0..legacy_batch {
            legacy_synced =
                legacy_quadratic_sync(black_box(&world), black_box(&mut legacy_society));
        }
        *sample = t0.elapsed().as_secs_f64() * 1e6 / legacy_batch as f64;
    }
    black_box(legacy_synced);
    legacy_samples.sort_by(f64::total_cmp);
    let legacy_us = legacy_samples[legacy_samples.len() / 2];

    assert_eq!(last_report.synced_cars, CROWDED_CARS);
    assert_eq!(legacy_synced, CROWDED_CARS);
    let projected_total: u32 = society.traffic.edges.iter().map(|e| e.vehicles).sum();
    assert_eq!(projected_total as usize, CROWDED_CARS);

    let speedup = legacy_us / sync_us.max(1e-6);
    println!(
        "living_adapter crowded street sync (C={CROWDED_CARS}): linear_O(C)={sync_us:.2}us vs legacy_O(C^2)={legacy_us:.2}us | speedup={speedup:.1}x"
    );

    if cfg!(not(debug_assertions)) {
        assert!(
            speedup >= 50.0,
            "expected >= 50x speedup over legacy O(C^2) sync, got {speedup:.1}x (linear={sync_us:.2}us, legacy={legacy_us:.2}us)"
        );
        assert!(
            sync_us < 200.0,
            "expected O(C) sync_world < 200us for {CROWDED_CARS} cars, got {sync_us:.2}us"
        );
    }
}

#[test]
fn nearest_road_matches_focus_from_world_pos() {
    let world = World::county(7, 2, 16);
    let graph = LivingLandRoadGraph::from_world(&world);
    assert_nearest_road_matches(&world.land, &graph);

    // Also exercise the active RoadSpatialGrid path (> 64 roads).
    let large_land = Land::grow(7, 4, 24);
    assert!(
        large_land.roads.len() > 64,
        "expected > 64 roads to activate RoadSpatialGrid, got {}",
        large_land.roads.len()
    );
    let large_graph = LivingLandRoadGraph::from_land(&large_land);
    assert_nearest_road_matches(&large_land, &large_graph);

    // Empty land parity.
    let empty_land = Land::default();
    let empty_graph = LivingLandRoadGraph::from_land(&empty_land);
    assert_eq!(empty_graph.nearest_road(&empty_land, Vec2::ZERO), None);
    assert_eq!(
        LivingBodyBridge::focus_from_world_pos(&empty_land, Vec2::ZERO),
        None
    );
    assert_eq!(
        empty_graph.nearest_road(&empty_land, Vec2::new(f32::NAN, 0.0)),
        None
    );
}
